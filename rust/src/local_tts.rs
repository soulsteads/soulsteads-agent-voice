//! Native speech engines. Both yield mono 24 kHz frames and stop on a failed send.
use crate::{AudioDevice, accelerator::Hardware};
use anyhow::{Context, Result, ensure};
use ptts::{
    checkpoint::{Checkpoint, ResolveOptions},
    flow_lm::{NormalRng, StepInput},
    preprocess::Lang,
    synth::{DeviceKind, Quant, Synth},
    tok::Tok,
    transformer::{LayerAttentionState, StreamingMHAState, StreamingTransformerState},
    tts_model::{TTSModel, prepare_text_prompt, split_into_best_sentences},
};
use std::path::Path;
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

pub fn phonon(path: &Path, device: AudioDevice) -> Result<Synth> {
    use candle_core::quantized::GgmlDType;
    let root = path.parent().context("Missing Phonon directory")?;
    let layout = crate::gguf::Layout::inspect(path)?;
    ensure!(layout.family == "rust-phonon", "Expected Phonon GGUF");
    // Vulkan and Metal accept float linears. The xn reader expands quantized GGUF
    // tensors at load time when the requested compute type is F32.
    let quant = match (layout.dtype, device) {
        (GgmlDType::Q8_0, AudioDevice::Cpu | AudioDevice::Cuda) => Quant::Q80,
        (GgmlDType::Q4K, AudioDevice::Cpu) => Quant::Q4k,
        _ => Quant::F32,
    };
    let backend = match device {
        AudioDevice::Auto => anyhow::bail!("Unresolved audio device"),
        AudioDevice::Cpu => DeviceKind::Cpu,
        AudioDevice::Vulkan => DeviceKind::Vulkan,
        AudioDevice::Cuda => DeviceKind::Cuda,
        AudioDevice::Metal => DeviceKind::Metal,
        AudioDevice::Webgpu => anyhow::bail!("Phonon does not support WebGPU"),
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
    Ok(synth)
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

pub trait Pocket: Send {
    fn stream(
        &self,
        text: &str,
        voice: &str,
        emit: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()>;
}

struct PocketModel<Q: BackendQ<T = f32>> {
    model: TTSModel<Q>,
    alba: Voice<Q::B>,
    marius: Voice<Q::B>,
}

pub fn pocket(path: &Path, device: AudioDevice, packed_q8: bool) -> Result<Box<dyn Pocket>> {
    let mut gguf_reader = None;
    let mut packed = false;
    if path.extension().is_some_and(|s| s == "gguf") {
        use std::io::Seek;
        let mut file = crate::gguf::Reader::open(path)?;
        let (layout, _) = crate::gguf::Layout::read(&mut file)?;
        ensure!(layout.family == "rust-pocket", "Expected Pocket GGUF");
        file.rewind()?;
        packed = packed_q8 && layout.dtype == candle_core::quantized::GgmlDType::Q8_0;
        gguf_reader = Some(file);
    }
    match device.open()?.for_weights(packed)? {
        Hardware::Cpu if packed => {
            PocketModel::<xn::quantized::Q80F32>::load(path, &xn::CPU, gguf_reader)
        }
        Hardware::Cpu => PocketModel::<Unquantized<f32, _>>::load(path, &xn::CPU, gguf_reader),
        #[cfg(feature = "vulkan")]
        Hardware::Vulkan(d) => PocketModel::<Unquantized<f32, _>>::load(path, &d, gguf_reader),
        #[cfg(feature = "audio-cuda")]
        Hardware::Cuda(d) if packed => {
            PocketModel::<xn::cuda_backend::q8::Q8<f32>>::load(path, &d, gguf_reader)
        }
        #[cfg(feature = "audio-cuda")]
        Hardware::Cuda(d) => PocketModel::<Unquantized<f32, _>>::load(path, &d, gguf_reader),
        #[cfg(any(feature = "webgpu", feature = "vulkan"))]
        Hardware::Webgpu(d) if packed => {
            PocketModel::<xn::webgpu_backend::quantization::Q8F32>::load(path, &d, gguf_reader)
        }
        #[cfg(any(feature = "webgpu", feature = "vulkan"))]
        Hardware::Webgpu(d) => PocketModel::<Unquantized<f32, _>>::load(path, &d, gguf_reader),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Hardware::Metal(d) if packed => {
            PocketModel::<xn::metal_backend::q8::Q8<f32>>::load(path, &d, gguf_reader)
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Hardware::Metal(d) => PocketModel::<Unquantized<f32, _>>::load(path, &d, gguf_reader),
    }
}

impl<Q: BackendQ<T = f32>> PocketModel<Q> {
    fn load(
        path: &Path,
        device: &Q::B,
        gguf_reader: Option<crate::gguf::Reader>,
    ) -> Result<Box<dyn Pocket>> {
        let root = path.parent().context("Missing Pocket TTS directory")?;
        let cfg = serde_json::from_str(include_str!("../../assets/pocket-english.json"))?;
        let weights = match gguf_reader {
            Some(file) => {
                xn::nn::VB::load_gguf_with_key_map(file, device.clone(), ptts::loader::remap_key)?
                    .root()
            }
            None => ptts::loader::load_weights::<Q>(path, device)?,
        };
        let tokenizer = Tok::open(&root.join("tokenizer.json"))?;
        let model = TTSModel::load(&weights, Box::new(tokenizer), &cfg, &Default::default())?;
        Ok(Box::new(Self {
            model,
            alba: Voice::load(&root.join("alba.safetensors"), device)?,
            marius: Voice::load(&root.join("marius.safetensors"), device)?,
        }))
    }
}
impl<Q: BackendQ<T = f32>> Pocket for PocketModel<Q> {
    fn stream(
        &self,
        text: &str,
        voice: &str,
        emit: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        let voice = match voice {
            "alba" => &self.alba,
            "marius" => &self.marius,
            _ => anyhow::bail!("Unknown Pocket TTS voice"),
        };
        let tokenizer = self
            .model
            .flow_lm
            .conditioner
            .tokenizer
            .as_deref()
            .context("Missing Pocket TTS tokenizer")?;
        let mut rng = NormalRng::new(0.7, 42)?;
        for chunk in split_into_best_sentences(tokenizer, text, None)? {
            let (prompt, tail) = prepare_text_prompt(&chunk);
            let tokens = tokenizer.encode(&prompt)?;
            let limit = (5 * tokens.len() + 40).min(1024);
            let budget = voice.length + tokens.len() + limit + 1;
            let mut state = self.model.init_flow_lm_state(1, 1)?;
            state.flow_lm_state.transformer_state = voice.prefix.with_seq_budget(budget)?;
            self.model.prompt_text(&mut state, &tokens)?;
            let mut mimi = self.model.init_mimi_state(1)?;
            let mut previous = None;
            let mut stop = limit;
            for i in 0..limit {
                let input = previous
                    .as_ref()
                    .map_or(StepInput::Bos { batch: 1 }, StepInput::Latent);
                let (latent, eos) = self.model.generate_step(&mut state, input, &mut rng)?;
                if eos {
                    stop = stop.min(i + tail + 2);
                }
                if i >= stop {
                    break;
                }
                emit(self.model.decode_latent(&latent, &mut mimi)?.to_vec()?)?;
                previous = Some(latent);
            }
        }
        Ok(())
    }
}
