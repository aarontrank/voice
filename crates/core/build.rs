//! Checks that gated assets exist before `include_bytes!` reaches them.
//!
//! Without this the failure is `couldn't read .../tagger.bin: No such file or
//! directory` pointing into library source, which tells a first-time builder
//! nothing about what to run. The assets are generated rather than committed
//! (see README, Licensing), so a fresh clone hits this every time.

use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=../../assets");

    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(|p| p.join("assets"))
        .unwrap_or_else(|| Path::new("assets").to_path_buf());

    let mut missing: Vec<(&str, &str)> = Vec::new();
    if std::env::var("CARGO_FEATURE_EMBEDDED_MODEL").is_ok() && !root.join("tagger.bin").exists() {
        missing.push((
            "assets/tagger.bin",
            "cargo run --release -p train-tagger -- --iters 10",
        ));
    }
    if std::env::var("CARGO_FEATURE_EMBEDDED_BACKGROUND").is_ok() {
        for f in [
            "background_stats.json",
            "background_impostors.bin",
            "background_phrases.bin",
            "background_windows.bin",
            "background_windows.json",
        ] {
            if !root.join(f).exists() {
                missing.push((
                    "assets/background_*",
                    "cargo run --release -p build-background -- data/treebanks assets",
                ));
                break;
            }
        }
    }

    if !missing.is_empty() {
        eprintln!("\n  This build needs generated assets that are not in the repository.");
        eprintln!("  They are built from Universal Dependencies treebanks, whose licenses");
        eprintln!("  do not permit redistributing derived data — so you generate them once,");
        eprintln!("  locally, for your own use.\n");
        eprintln!("  The easy path:\n      ./install.sh\n");
        eprintln!("  Or by hand:");
        eprintln!("      ./scripts/fetch-corpora.sh");
        for (what, how) in &missing {
            eprintln!("      {how:<62}  # {what}");
        }
        eprintln!();
        panic!("missing generated assets");
    }
}
