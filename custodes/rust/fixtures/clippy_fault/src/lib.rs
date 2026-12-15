// Planted fault: valid Rust that rustc accepts without a warning, but Clippy's default set flags.
// `clippy::needless_return` is in the `style` group (warn by default, not nursery or pedantic), so
// `cargo clippy -- -D warnings` must fail on it. rust/fixtures/run_clippy_fault.sh asserts exactly that.
pub fn planted(x: u32) -> u32 {
    return x + 1;
}
