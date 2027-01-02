//! Native speech engines. Both yield mono 24 kHz frames and stop on a failed send.
use crate::{AudioDevice, accelerator::Hardware, gguf::Packing};
use anyhow::{Context, Result, ensure};
use ptts::{
    checkpoint::{Checkpoint, ResolveOptions},
    flow_lm::{FlowLMState, NormalRng, StepInput},
    plan::{self, EosPolicy, FadeIn},
    preprocess::Lang,
    synth::{DeviceKind, Quant, Synth},
    tok::Tok,
    transformer::{LayerAttentionState, StreamingMHAState, StreamingTransformerState},
    tts_model::{MAX_TOKENS_PER_CHUNK, TTSModel, TTSState, split_into_best_sentences},
};
use std::{io::Seek, path::Path};
use xn::{Backend, BackendQ, Tensor, Unquantized};

/// Streaming presets list their default speaker first.
pub fn voices<'a>(family: &str, _config: &'a crate::Config) -> Option<Vec<&'a str>> {
    match family {
        "rust-phonon" => Some(vec!["default"]),
        "rust-pocket" => Some(vec!["alba", "marius"]),
        #[cfg(feature = "candle-tts")]
        "rust-vibevoice" => Some(vec!["en-Emma_woman", "en-Davis_man"]),
        #[cfg(feature = "onnx")]
        family if crate::chatterbox::supports(family) => Some(
            std::iter::once("default")
                .chain(
                    _config
                        .chatterbox_voices
                        .keys()
                        .map(String::as_str)
                        .filter(|&name| name != "default"),
                )
                .collect(),
        ),
        _ => None,
    }
}

pub fn phonon(
    path: &Path,
    device: AudioDevice,
    packing: Packing,
) -> Result<Box<dyn StreamingVoice>> {
    let root = path.parent().context("Missing Phonon directory")?;
    let mut file = crate::gguf::Reader::open(path)?;
    let (layout, _) = crate::gguf::Layout::read(&mut file)?;
    ensure!(layout.family == "rust-phonon", "Expected Phonon GGUF");
    let packed = packing.for_flow(&layout);
    // ptts's high-level builder has no WebGPU backend or packed Metal/Vulkan
    // variants. Use the same generic flow LM and codec as Pocket for those.
    if packed == Packing::CpuBlocks
        || file.translated()
        || device == AudioDevice::Webgpu
        || (packed == Packing::Q4K && device == AudioDevice::Cuda)
        || (packed == Packing::Q8 && matches!(device, AudioDevice::Vulkan | AudioDevice::Metal))
    {
        file.rewind()?;
        return load_flow(path, device, packed, Some(file), Family::Phonon);
    }
    drop(file);
    let quant = match packed {
        Packing::Q8 => Quant::Q80,
        Packing::Q4K => Quant::Q4k,
        Packing::Dense => Quant::F32,
        Packing::CpuBlocks => unreachable!("uses the generic flow loader"),
    };
    let backend = match device {
        AudioDevice::Auto => anyhow::bail!("Unresolved audio device"),
        AudioDevice::Cpu => DeviceKind::Cpu,
        AudioDevice::Vulkan => DeviceKind::Vulkan,
        AudioDevice::Cuda => DeviceKind::Cuda,
        AudioDevice::Metal => DeviceKind::Metal,
        AudioDevice::Webgpu => unreachable!("WebGPU uses the flow model"),
    };
    let ck = Checkpoint::resolve(
        root,
        ResolveOptions {
            quant,
            weights: Some(
                path.file_name()
                    .and_then(|s| s.to_str())
                    .context("Invalid GGUF file name")?,
            ),
        },
    )?;
    let mut synth = ck.builder(Lang::En).device(backend).build()?;
    ck.register_voices(&mut synth);
    ensure!(
        synth.sample_rate() == 24000,
        "Unexpected Phonon sample rate"
    );
    Ok(Box::new(synth))
}

impl StreamingVoice for Synth {
    fn stream_audio(
        &self,
        text: &str,
        _voice: &str,
        emit: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        for frame in self.stream(text)? {
            emit(frame?)?;
        }
        Ok(())
    }
}

struct Voice<B: Backend> {
    prefix: StreamingTransformerState<f32, B>,
    length: usize,
}

impl<B: Backend> Voice<B> {
    // Kyutai's public preset files store the prefilled attention state, with
    // keys and values in separate planes. Only the prefix before offset is used.
    fn load(path: &Path, device: &B) -> Result<Self> {
        let data = candle_core::safetensors::load(path, &candle_core::Device::Cpu)?;
        let mut layer_states = Vec::new();
        let mut length = 0;
        for layer in 0..6 {
            let name = format!("transformer.layers.{layer}.self_attn");
            let offset = data
                .get(&format!("{name}/offset"))
                .context("Missing voice offset")?;
            let used = usize::try_from(offset.squeeze(0)?.to_scalar::<i64>()?)?;
            let cache = data
                .get(&format!("{name}/cache"))
                .context("Missing voice cache")?;
            let (planes, batch, capacity, heads, dim) = cache.dims5()?;
            ensure!(
                (planes, batch, heads, dim) == (2, 1, 16, 64)
                    && used > 0
                    && used <= capacity
                    && (layer == 0 || used == length),
                "Incompatible Pocket TTS voice"
            );
            length = used;
            let plane = |i| -> Result<_> {
                let values = cache
                    .get(i)?
                    .narrow(1, 0, used)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                Ok(Tensor::from_vec(values, (1, used, heads, dim), device)?)
            };
            layer_states.push(LayerAttentionState::FlowLm(StreamingMHAState {
                k_cache: plane(0)?,
                v_cache: plane(1)?,
                current_end: used,
                ring: None,
            }));
        }
        Ok(Self {
            prefix: StreamingTransformerState { layer_states },
            length,
        })
    }
}

pub trait StreamingVoice: Send {
    fn stream_audio(
        &self,
        text: &str,
        voice: &str,
        emit: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()>;
}

#[derive(Clone, Copy)]
enum Family {
    Phonon,
    Pocket,
}

enum Voices<B: Backend> {
    Phonon(Voice<B>),
    Pocket { alba: Voice<B>, marius: Voice<B> },
}

struct FlowModel<Q: BackendQ<T = f32>> {
    model: TTSModel<Q>,
    voices: Voices<Q::B>,
    frame_rate: f64,
}

pub fn pocket(
    path: &Path,
    device: AudioDevice,
    packing: Packing,
) -> Result<Box<dyn StreamingVoice>> {
    let mut gguf_reader = None;
    let mut packed = Packing::Dense;
    if path.extension().is_some_and(|s| s == "gguf") {
        let mut file = crate::gguf::Reader::open(path)?;
        let (layout, _) = crate::gguf::Layout::read(&mut file)?;
        ensure!(layout.family == "rust-pocket", "Expected Pocket GGUF");
        file.rewind()?;
        packed = packing.for_flow(&layout);
        gguf_reader = Some(file);
    }
    load_flow(path, device, packed, gguf_reader, Family::Pocket)
}

fn load_flow(
    path: &Path,
    device: AudioDevice,
    packed: Packing,
    gguf_reader: Option<crate::gguf::Reader>,
    family: Family,
) -> Result<Box<dyn StreamingVoice>> {
    match device.open()?.for_weights(packed == Packing::Q8)? {
        Hardware::Cpu if packed == Packing::Q4K => {
            FlowModel::<xn::quantized::Q4kF32>::load(path, &xn::CPU, gguf_reader, family)
        }
        #[cfg(feature = "audio-cuda")]
        Hardware::Cuda(d) if packed == Packing::Q4K => {
            FlowModel::<crate::accelerator::q4k::Q4K>::load(path, &d, gguf_reader, family)
        }
        // xn preserves the original dtype of each GGUF QTensor here.
        // Q80F32 specifies only the fallback for a non-GGUF dense source.
        Hardware::Cpu if matches!(packed, Packing::Q8 | Packing::CpuBlocks) => {
            FlowModel::<xn::quantized::Q80F32>::load(path, &xn::CPU, gguf_reader, family)
        }
        Hardware::Cpu => {
            FlowModel::<Unquantized<f32, _>>::load(path, &xn::CPU, gguf_reader, family)
        }
        #[cfg(feature = "vulkan")]
        Hardware::Vulkan(d) => {
            FlowModel::<Unquantized<f32, _>>::load(path, &d, gguf_reader, family)
        }
        #[cfg(feature = "audio-cuda")]
        Hardware::Cuda(d) if packed == Packing::Q8 => FlowModel::<
            crate::accelerator::tiled::TiledQ8<xn::cuda_backend::q8::Q8<f32>>,
        >::load(path, &d, gguf_reader, family),
        #[cfg(feature = "audio-cuda")]
        Hardware::Cuda(d) => FlowModel::<Unquantized<f32, _>>::load(path, &d, gguf_reader, family),
        #[cfg(any(feature = "webgpu", feature = "vulkan"))]
        Hardware::Webgpu(d) if packed == Packing::Q8 => FlowModel::<
            xn::webgpu_backend::quantization::Q8F32,
        >::load(
            path, &d, gguf_reader, family
        ),
        #[cfg(any(feature = "webgpu", feature = "vulkan"))]
        Hardware::Webgpu(d) => {
            FlowModel::<Unquantized<f32, _>>::load(path, &d, gguf_reader, family)
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Hardware::Metal(d) if packed == Packing::Q8 => FlowModel::<
            crate::accelerator::tiled::TiledQ8<xn::metal_backend::q8::Q8<f32>>,
        >::load(
            path, &d, gguf_reader, family
        ),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Hardware::Metal(d) => FlowModel::<Unquantized<f32, _>>::load(path, &d, gguf_reader, family),
    }
}

impl<Q: BackendQ<T = f32>> FlowModel<Q> {
    fn load(
        path: &Path,
        device: &Q::B,
        gguf_reader: Option<crate::gguf::Reader>,
        family: Family,
    ) -> Result<Box<dyn StreamingVoice>> {
        let root = path.parent().context("Missing voice directory")?;
        let cfg = match family {
            Family::Pocket => {
                serde_json::from_str(include_str!("../../assets/pocket-english.json"))?
            }
            Family::Phonon => ptts::checkpoint::read_config(root.join("config.json"))?,
        };
        ensure!(
            cfg.mimi.sample_rate == 24000 && cfg.mimi.frame_rate == 12.5,
            "Expected a 24 kHz, 12.5 fps voice"
        );
        let weights = match gguf_reader {
            Some(file) => {
                xn::nn::VB::load_gguf_with_key_map(file, device.clone(), ptts::loader::remap_key)?
                    .root()
            }
            None => ptts::loader::load_weights::<Q>(path, device)?,
        };
        let tokenizer = Tok::open(&root.join("tokenizer.json"))?;
        let model = TTSModel::<Q>::load(&weights, Box::new(tokenizer), &cfg, &Default::default())?;
        let voices = match family {
            Family::Pocket => Voices::Pocket {
                alba: Voice::load(&root.join("alba.safetensors"), device)?,
                marius: Voice::load(&root.join("marius.safetensors"), device)?,
            },
            Family::Phonon => {
                let embedding = ptts::loader::load_voice_emb(
                    &root.join("default-voice.safetensors"),
                    cfg.embeddings_ext.as_deref(),
                    model.speaker_proj(),
                    device,
                )?;
                let length = model.voice_prompt_len(embedding.dims3()?.1);
                let mut state = model.init_flow_lm_state(1, length)?;
                model.prompt_audio(&mut state, &embedding)?;
                Voices::Phonon(Voice {
                    prefix: state.flow_lm_state.transformer_state,
                    length,
                })
            }
        };
        Ok(Box::new(Self {
            model,
            voices,
            frame_rate: cfg.mimi.frame_rate,
        }))
    }
}

// Batch size one. Keep the termination logit on-device through codec
// decoding, then read it back alongside the PCM in one transfer.
fn read_frame<B: Backend>(pcm: Tensor<f32, B>, logit: Tensor<f32, B>) -> Result<(Vec<f32>, f32)> {
    ensure!(
        logit.elem_count() == 1,
        "Expected a single speech termination logit"
    );
    if std::any::TypeId::of::<B>() == std::any::TypeId::of::<xn::CpuDevice>() {
        return Ok((pcm.to_vec()?, logit.to_vec()?[0]));
    }
    combined_readback(pcm, logit)
}

fn combined_readback<B: Backend>(
    pcm: Tensor<f32, B>,
    logit: Tensor<f32, B>,
) -> Result<(Vec<f32>, f32)> {
    let mut samples = Tensor::cat(
        &[&pcm.reshape((pcm.elem_count(),))?, &logit.reshape((1,))?],
        0,
    )?
    .to_vec()?;
    let value = samples.pop().context("Missing speech termination logit")?;
    Ok((samples, value))
}

impl<Q: BackendQ<T = f32>> StreamingVoice for FlowModel<Q> {
    fn stream_audio(
        &self,
        text: &str,
        voice: &str,
        emit: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        let tokenizer = self
            .model
            .flow_lm
            .conditioner
            .tokenizer
            .as_deref()
            .context("Missing voice tokenizer")?;
        let (voice, chunks, mut rng, phonon) = match &self.voices {
            Voices::Phonon(default) => {
                let chunks = plan::chunks(
                    tokenizer,
                    text,
                    Lang::En.into(),
                    MAX_TOKENS_PER_CHUNK,
                    self.frame_rate,
                )?;
                (
                    default,
                    chunks,
                    NormalRng::new(0.3, 4242424242424242)?,
                    true,
                )
            }
            Voices::Pocket { alba, marius } => {
                let speaker = match voice {
                    "alba" => alba,
                    "marius" => marius,
                    _ => anyhow::bail!("Unknown Pocket TTS voice"),
                };
                let mut chunks = Vec::new();
                for sentence in split_into_best_sentences(tokenizer, text, None)? {
                    let mut chunk = plan::Chunk::new(sentence, tokenizer, self.frame_rate)?;
                    // Preserve Pocket's frame limit and one extra tail frame.
                    chunk.frame_budget = (5 * chunk.tokens.len() + 40).min(1024);
                    chunk.frames_after_eos += 1;
                    chunks.push(chunk);
                }
                (speaker, chunks, NormalRng::new(0.7, 42)?, false)
            }
        };
        for chunk in chunks {
            let budget = voice.length + chunk.tokens.len() + chunk.frame_budget + 1;
            // Each utterance owns its writable cache. No dummy one-frame
            // transformer allocation before copying the immutable prefix.
            let prefix = voice.prefix.with_seq_budget(budget)?;
            let mut state = TTSState {
                flow_lm_state: FlowLMState::new(prefix, None),
            };
            self.model.prompt_text_and_bos(&mut state, &chunk.tokens)?;
            let mut mimi = self.model.init_mimi_state(1)?;
            let mut previous = None;
            let mut eos = EosPolicy::new(chunk.frames_after_eos);
            let mut fade = FadeIn::new(24000);
            for _ in 0..chunk.frame_budget {
                let input = previous
                    .as_ref()
                    .map_or(StepInput::Bos { batch: 1 }, StepInput::Latent);
                let (latent, logit) = self
                    .model
                    .generate_step_parts(&mut state, input, &mut rng)?;
                let decoded = self.model.decode_latent(&latent, &mut mimi)?;
                let (mut samples, value) = read_frame(decoded, logit)?;
                if phonon {
                    fade.apply(&mut samples);
                }
                emit(samples)?;
                if eos.should_stop(self.model.eos_from_logit(&[value])) {
                    break;
                }
                previous = Some(latent);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combined_frame_keeps_stop_signal_out_of_audio() -> Result<()> {
        let samples = vec![0.0, -0.25, 0.75, -0.5];
        let pcm = Tensor::from_vec(samples.clone(), (1, 1, 4), &xn::CPU)?;
        let end = Tensor::from_vec(vec![5.0], (1, 1), &xn::CPU)?;
        assert_eq!(
            combined_readback(pcm.clone(), end.clone())?,
            (samples.clone(), 5.0)
        );
        assert_eq!(read_frame(pcm.clone(), end)?, (samples, 5.0));
        assert!(read_frame(pcm, Tensor::zeros((2,), &xn::CPU)?).is_err());
        Ok(())
    }
}
