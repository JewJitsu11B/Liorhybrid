//! The version `custodiet --version` prints: the one of pyproject.toml, since a release may have four parts and Cargo
//! allows three. A build without that file beside it (a crate taken out of the checkout) falls back to Cargo's.
fn main() {
    let path = "../../pyproject.toml";
    println!("cargo:rerun-if-changed={path}");
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let project = text.split("\n[project]").nth(1).and_then(|t| t.split("\n[").next()).unwrap_or_default();
    let found = project
        .lines()
        .find_map(|l| l.strip_prefix("version = \""))
        .and_then(|l| l.split('"').next())
        .map(str::to_owned);
    let version = found.unwrap_or_else(|| std::env::var("CARGO_PKG_VERSION").unwrap());
    println!("cargo:rustc-env=CUSTODIET_VERSION={version}");
}
