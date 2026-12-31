//! Keep the portable runtime free of native build tools even when optional
//! integrations are enabled in the parent test invocation.
use std::process::Command;

#[test]
fn portable_graph_excludes_native_backends() {
    let graph = Command::new(env!("CARGO"))
        .args([
            "tree",
            "--offline",
            "--locked",
            "--no-default-features",
            "--edges",
            "normal,build",
            "--prefix",
            "none",
            "--format",
            "{p}",
        ])
        .output()
        .expect("cargo tree");
    assert!(
        graph.status.success(),
        "{}",
        String::from_utf8_lossy(&graph.stderr)
    );
    let packages = String::from_utf8(graph.stdout).unwrap();
    for line in packages.lines() {
        let name = line.split_whitespace().next().unwrap_or_default();
        assert!(
            !matches!(
                name,
                "cc" | "cmake"
                    | "bindgen"
                    | "onig_sys"
                    | "ring"
                    | "aws-lc-sys"
                    | "openssl-sys"
                    | "pyo3"
                    | "pyo3-ffi"
                    | "ort-sys"
                    | "sherpa-onnx-sys"
                    | "webrtc-sys"
            ),
            "Unexpected native dependency {line}"
        );
    }
    assert!(packages.contains("ffai-mercury v"));
}

#[test]
fn service_starts_without_tools_on_path() {
    let result = Command::new(env!("CARGO_BIN_EXE_soulsteads-voice"))
        .env("PATH", "")
        .arg("catalog")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let list = String::from_utf8(result.stdout).unwrap();
    assert!(list.lines().any(|line| line.starts_with("tts piper ")));
    assert!(
        list.lines()
            .any(|line| line.starts_with("stt whisper-tiny.en "))
    );
}

#[cfg(not(feature = "https"))]
#[test]
fn default_installer_never_sends_plaintext_downloads() {
    let temp = tempfile::tempdir().unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_soulsteads-voice"))
        .env("HOME", temp.path())
        .args(["install", "piper"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("install --from"));
}
