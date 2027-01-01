fn main() {
    #[cfg(feature = "audio-cuda")]
    bindgen_cuda::Builder::default()
        .kernel_paths(vec!["src/accelerator/q4k.cu"])
        .build_ptx()
        .expect("compile Q4_K CUDA kernel");
    // sherpa-onnx-sys copies shared libraries beside the binary. Cargo does
    // not propagate its linker arguments from the dependency to this target.
    if cfg!(feature = "shared") || cfg!(all(feature = "livekit", feature = "onnx")) {
        match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
            Ok("linux") => println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN"),
            Ok("macos") => println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path"),
            _ => {}
        }
    }
}
