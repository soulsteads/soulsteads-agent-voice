#![cfg(target_os = "macos")]

//! Apple-specific device constructors. This dependency is built only on macOS.
pub use xn::MetalDevice;

pub fn candle() -> candle_core::Result<candle_core::Device> {
    candle_core::Device::new_metal(0)
}
