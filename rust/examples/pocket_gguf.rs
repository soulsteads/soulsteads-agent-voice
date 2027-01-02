//! Convert the installed English Pocket TTS weights to a local GGUF.
//! The tokenizer and voice presets remain next to the converted file.
use anyhow::{Result, ensure};
use candle_core::{
    Device,
    quantized::{GgmlDType, QTensor, gguf_file},
    safetensors,
};
use clap::{Parser, ValueEnum};
use std::{
    io::{BufWriter, Write},
    path::PathBuf,
};

#[derive(Clone, Copy, ValueEnum)]
enum Quant {
    #[value(alias = "q8_0")]
    Q8,
    #[value(name = "q4_0")]
    Q40,
    #[value(name = "q4_1")]
    Q41,
    #[value(name = "q5_0")]
    Q50,
    #[value(name = "q5_1")]
    Q51,
    Q2k,
    Q3k,
    Q4k,
    Q5k,
    Q6k,
}

#[derive(Parser)]
struct Args {
    /// Directory containing the original model.safetensors and preset voices
    directory: PathBuf,
    /// Quantization for the flow transformer projections
    #[arg(long, value_enum, default_value = "q8")]
    quant: Quant,
}

fn main() -> Result<()> {
    let Args {
        directory: root,
        quant,
    } = Args::parse();
    let (filename, projection) = match quant {
        Quant::Q8 => ("pocket-tts.q8.gguf", GgmlDType::Q8_0),
        Quant::Q40 => ("pocket-tts.q4_0.gguf", GgmlDType::Q4_0),
        Quant::Q41 => ("pocket-tts.q4_1.gguf", GgmlDType::Q4_1),
        Quant::Q50 => ("pocket-tts.q5_0.gguf", GgmlDType::Q5_0),
        Quant::Q51 => ("pocket-tts.q5_1.gguf", GgmlDType::Q5_1),
        Quant::Q2k => ("pocket-tts.q2k.gguf", GgmlDType::Q2K),
        Quant::Q3k => ("pocket-tts.q3k.gguf", GgmlDType::Q3K),
        Quant::Q5k => ("pocket-tts.q5k.gguf", GgmlDType::Q5K),
        Quant::Q6k => ("pocket-tts.q6k.gguf", GgmlDType::Q6K),
        Quant::Q4k => ("pocket-tts.q4k.gguf", GgmlDType::Q4K),
    };
    let dest = root.join(filename);
    ensure!(!dest.exists(), "Output already exists");
    let weights = safetensors::load(root.join("model.safetensors"), &Device::Cpu)?;
    ensure!(
        weights
            .get("flow_lm.transformer.layers.0.linear1.weight")
            .is_some_and(|t| t.dims() == [4096, 1024])
            && weights.contains_key("flow_lm.bos_emb"),
        "Expected English Pocket TTS weights"
    );
    let mut tensors = Vec::new();
    for (name, tensor) in weights {
        // Keep the codec and small tensors at their original BF16 precision.
        let ty = if name.starts_with("flow_lm.transformer.layers.")
            && tensor.rank() == 2
            && name.ends_with(".weight")
        {
            projection
        } else {
            GgmlDType::BF16
        };
        tensors.push((name, QTensor::quantize(&tensor, ty)?));
    }
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    let refs: Vec<_> = tensors.iter().map(|(k, t)| (k.as_str(), t)).collect();
    let mut file = tempfile::NamedTempFile::new_in(&root)?;
    {
        let mut writer = BufWriter::new(&mut file);
        gguf_file::write(
            &mut writer,
            &[(
                "general.architecture",
                &gguf_file::Value::String("pocket-tts".into()),
            )],
            &refs,
        )?;
        writer.flush()?;
    }
    file.persist_noclobber(&dest)?;
    println!("{}", dest.display());
    Ok(())
}
