//! CPU speech engines. Both yield mono 24 kHz frames and stop on a failed send.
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
use xn::{CpuDevice, Tensor, Unquantized};

/// Streaming presets list their default speaker first.
pub fn voices(family: &str) -> Option<&'static [&'static str]> {
    match family {
        "rust-phonon" => Some(&["default"]),
        "rust-pocket" => Some(&["alba", "marius"]),
        #[cfg(feature = "candle-tts")]
        "rust-vibevoice" => Some(&["en-Emma_woman", "en-Davis_man"]),
        _ => None,
    }
}

pub fn phonon(root: &Path) -> Result<Synth> {
    let ck = Checkpoint::resolve(
        root,
        ResolveOptions {
            quant: Quant::Q80,
            weights: None,
        },
    )?;
    let mut synth = ck.builder(Lang::En).device(DeviceKind::Cpu).build()?;
    ck.register_voices(&mut synth);
    ensure!(
        synth.sample_rate() == 24000,
        "Unexpected Phonon sample rate"
    );
    Ok(synth)
}

type Backend = Unquantized<f32, CpuDevice>;
type Prefix = StreamingTransformerState<f32, CpuDevice>;

struct Voice {
    prefix: Prefix,
    length: usize,
}

impl Voice {
    // Kyutai's public preset files store the prefilled attention state, with
    // keys and values in separate planes. Only the prefix before offset is used.
    fn load(path: &Path) -> Result<Self> {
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
                Ok(Tensor::from_vec(values, (1, used, heads, dim), &xn::CPU)?)
            };
            layer_states.push(LayerAttentionState::FlowLm(StreamingMHAState {
                k_cache: plane(0)?,
                v_cache: plane(1)?,
                current_end: used,
                ring: None,
            }));
        }
        Ok(Self {
            prefix: Prefix { layer_states },
            length,
        })
    }
}

pub struct Pocket {
    model: TTSModel<Backend>,
    alba: Voice,
    marius: Voice,
}

impl Pocket {
    pub fn load(root: &Path) -> Result<Self> {
        let cfg = serde_json::from_str(include_str!("../../assets/pocket-english.json"))?;
        let weights =
            ptts::loader::load_weights::<Backend>(&root.join("model.safetensors"), &xn::CPU)?;
        let tokenizer = Tok::open(&root.join("tokenizer.json"))?;
        let model = TTSModel::load(&weights, Box::new(tokenizer), &cfg, &Default::default())?;
        Ok(Self {
            model,
            alba: Voice::load(&root.join("alba.safetensors"))?,
            marius: Voice::load(&root.join("marius.safetensors"))?,
        })
    }

    pub fn stream(
        &self,
        text: &str,
        voice: &str,
        mut emit: impl FnMut(Vec<f32>) -> Result<()>,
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
