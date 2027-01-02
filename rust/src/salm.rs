//! Prepare the matching encoder, decoder and optional draft for NVIDIA's
//! separate NeMo-Speech.cpp runtime. Never register these as RNN-T weights.
use crate::{Weight, library};
use anyhow::{Context, Result, ensure};
use clap::{Args, ValueEnum};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq)]
enum Profile {
    Portable,
    #[value(name = "cuda-8")]
    Cuda8,
    #[value(name = "cuda-12")]
    Cuda12,
    #[value(name = "cuda-16")]
    Cuda16,
    #[value(name = "cuda-24")]
    Cuda24,
    #[value(name = "cuda-32")]
    Cuda32,
    Blackwell,
}

#[derive(Args)]
pub struct Options {
    /// Memory profile in GB. Blackwell selects NVFP4 and assumes at least 32 GB.
    #[arg(long, value_enum, default_value = "portable")]
    profile: Profile,
    /// Number of speculative tokens per step. Zero disables speculation.
    #[arg(long,value_parser=clap::value_parser!(u8).range(0..=15))]
    draft_tokens: Option<u8>,
    /// Use the separate DFlash2 draft on CUDA instead of the MTP head.
    #[arg(long)]
    dflash: bool,
    /// Download and verify missing files. Otherwise only print the plan.
    #[arg(long, conflicts_with = "from")]
    download: bool,
    /// Import from a directory containing the original GGUF filenames.
    #[arg(long)]
    from: Option<PathBuf>,
}

impl Options {
    pub fn prepare(&self, root: &Path) -> Result<Value> {
        let manifest: BTreeMap<String, Weight> =
            serde_json::from_str(include_str!("../../assets/nemotron-30b.json"))?;
        let dir = root.join("nemotron-3.5-transcribe-30b");
        use Profile::*;
        let decoder = if self.profile == Blackwell {
            "NVFP4"
        } else {
            "IQ4_NL"
        };
        let draft = self
            .draft_tokens
            .unwrap_or(if matches!(self.profile, Portable | Cuda24) {
                0
            } else {
                7
            });
        ensure!(
            self.profile != Portable || draft == 0,
            "Speculation requires a CUDA profile"
        );
        ensure!(
            !self.dflash || draft > 0,
            "DFlash2 requires a positive --draft-tokens count"
        );
        let mut parts = vec![&manifest["Encoder-F16"], &manifest[decoder]];
        let mut command = vec![
            "nemo-speech".to_owned(),
            "serve".into(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            "8080".into(),
            "--asr.model.name".into(),
            "salm".into(),
            "--asr-model".into(),
            dir.join(&parts[1].name).display().to_string(),
        ];
        let mut flag = |name: &str, value: String| {
            command.push(format!("--asr.salm.{name}"));
            command.push(value);
        };
        flag(
            "encoder_path",
            dir.join(&parts[0].name).display().to_string(),
        );
        flag("mtp_draft", draft.to_string());
        if self.dflash {
            let file = &manifest["DFlash2-BF16"];
            parts.push(file);
            flag("dflash_path", dir.join(&file.name).display().to_string());
        }
        // NVIDIA's SALM configuration guide. Smaller GPUs move expert
        // blocks to system memory and limit encoder concurrency.
        let settings: &[(&str, usize)] = match self.profile {
            Portable => {
                flag("batched", "false".into());
                &[
                    ("max_sequences", 1),
                    ("n_ctx_per_sequence", 32768),
                    ("max_context", 32768),
                ]
            }
            Cuda8 | Cuda12 | Cuda16 => {
                let layers = match self.profile {
                    Cuda8 => 53,
                    Cuda12 => 40,
                    _ => 28,
                };
                flag("n_cpu_moe", layers.to_string());
                &[
                    ("max_sequences", 1),
                    ("n_ctx_per_sequence", 32768),
                    ("max_context", 32768),
                    ("n_batch", 512),
                    ("encoder_max_batch", 1),
                    ("encoder_ahead_seconds", 600),
                ]
            }
            Cuda24 => &[
                ("max_sequences", 4),
                ("n_ctx_per_sequence", 8192),
                ("max_context", 32768),
                ("n_batch", 1024),
                ("encoder_max_batch", 4),
            ],
            Cuda32 | Blackwell => &[],
        };
        for (name, value) in settings {
            flag(name, value.to_string());
        }
        let installing = self.download || self.from.is_some();
        let bytes = parts.iter().map(|p| p.size).sum::<u64>();
        let missing = parts
            .iter()
            .filter(|p| !dir.join(&p.name).exists())
            .map(|p| p.size)
            .sum::<u64>();
        if installing {
            fs::create_dir_all(&dir)?;
            ensure!(
                missing <= fs2::available_space(&dir)?,
                "Insufficient space for {missing} missing bytes"
            );
            install(&dir, &parts, self.from.as_deref())?;
        }
        let files: Vec<_> = parts
            .iter()
            .map(|p| json!({"name":p.name,"bytes":p.size,"sha256":p.sha256,"url":p.url}))
            .collect();
        Ok(
            json!({"runtime":"NeMo-Speech.cpp","directory":dir,"files":files,"total_bytes":bytes,
            "verified":installing,"decoder":decoder,"draft_tokens":draft,
            "speculation":if self.dflash {"dflash2"} else if draft>0 {"mtp"} else {"off"},
            "argv":command}),
        )
    }
}

fn install(dir: &Path, parts: &[&Weight], source: Option<&Path>) -> Result<()> {
    let mut client = None;
    for part in parts {
        let path = dir.join(&part.name);
        eprintln!("Verifying {}", part.name);
        if path.try_exists()? {
            ensure!(
                path.symlink_metadata()?.is_file(),
                "Expected regular file {}",
                path.display()
            );
            library::verify(
                File::open(&path)?,
                io::sink(),
                part.size,
                &part.sha256,
                &|_, _| {},
            )
            .with_context(|| format!("Invalid cached file {}", path.display()))?;
            continue;
        }
        let input: Box<dyn Read> = if let Some(source) = source {
            Box::new(File::open(source.join(&part.name))?)
        } else {
            ensure!(
                cfg!(feature = "https"),
                "Use --from or build with --features https"
            );
            if client.is_none() {
                client = Some(
                    reqwest::blocking::Client::builder()
                        .https_only(true)
                        .timeout(Duration::from_secs(14400))
                        .build()?,
                );
            }
            Box::new(
                client
                    .as_ref()
                    .unwrap()
                    .get(&part.url)
                    .send()?
                    .error_for_status()?,
            )
        };
        // Publish each verified part separately so different profiles and
        // interrupted downloads can reuse the same multi-gigabyte files.
        let mut out = tempfile::NamedTempFile::new_in(dir)?;
        library::verify(
            input,
            out.as_file_mut(),
            part.size,
            &part.sha256,
            &|_, _| {},
        )?;
        out.persist_noclobber(path)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        opts: Options,
    }
    fn plan(args: &str) -> Result<Value> {
        let cli = Cli::try_parse_from(std::iter::once("test").chain(args.split_whitespace()))?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("missing");
        let plan = cli.opts.prepare(&path)?;
        assert!(!path.exists());
        Ok(plan)
    }
    #[test]
    fn deployment_profiles_select_matching_files_and_settings() -> Result<()> {
        let cpu = plan("")?;
        assert_eq!(cpu["total_bytes"], 22023215936u64);
        assert_eq!(cpu["speculation"], "off");
        assert!(plan("--draft-tokens 2").is_err());
        assert!(plan("--profile cuda-32 --draft-tokens 16").is_err());
        assert!(plan("--profile cuda-24 --dflash").is_err());
        let small = plan("--profile cuda-8")?;
        assert_eq!(small["speculation"], "mtp");
        assert!(
            small["argv"]
                .as_array()
                .unwrap()
                .windows(2)
                .any(|w| w[0] == "--asr.salm.n_cpu_moe" && w[1] == "53")
        );
        let gpu = plan("--profile blackwell --draft-tokens 5 --dflash")?;
        assert_eq!(gpu["decoder"], "NVFP4");
        assert_eq!(gpu["files"].as_array().unwrap().len(), 3);
        assert_eq!(gpu["draft_tokens"], 5);
        assert_eq!(gpu["speculation"], "dflash2");
        Ok(())
    }

    #[test]
    fn verified_import_preserves_existing_files() -> Result<()> {
        let mirror = tempfile::tempdir()?;
        let dest = tempfile::tempdir()?;
        let file = Weight {
            name: "decoder.gguf".into(),
            url: String::new(),
            size: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into(),
        };
        let input = mirror.path().join(&file.name);
        let output = dest.path().join(&file.name);
        fs::write(&input, "bad")?;
        assert!(install(dest.path(), &[&file], Some(mirror.path())).is_err());
        assert!(!output.exists());
        fs::write(&input, "abc")?;
        install(dest.path(), &[&file], Some(mirror.path()))?;
        install(dest.path(), &[&file], None)?;
        fs::write(&output, "xyz")?;
        assert!(install(dest.path(), &[&file], Some(mirror.path())).is_err());
        assert_eq!(fs::read(output)?, b"xyz");
        Ok(())
    }
}
