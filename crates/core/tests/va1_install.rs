//! install.sh, run against a throwaway repository and home with a stub `cargo`.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Sandbox(PathBuf);
impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Logs its arguments and produces what the real command would.
const CARGO: &str = r#"#!/bin/sh
echo "cargo $*" >> "$LOG"
case "$*" in
  *train-tagger*) echo model > assets/tagger.bin ;;
  *build-background*) for f in stats.json impostors.bin phrases.bin windows.bin windows.json; do
      echo new > "assets/background_$f"; done ;;
  *voice_analyzer_cli*) mkdir -p target/release
      printf '#!/bin/sh\nexit 0\n' > target/release/voice_analyzer
      chmod +x target/release/voice_analyzer ;;
esac
"#;
const FETCH: &str = "#!/bin/sh\necho fetch >> \"$LOG\"\n";

const ASSETS: [&str; 6] = [
    "tagger.bin",
    "background_stats.json",
    "background_impostors.bin",
    "background_phrases.bin",
    "background_windows.bin",
    "background_windows.json",
];

impl Sandbox {
    fn new(label: &str) -> Sandbox {
        let dir = std::env::temp_dir().join(format!("va1-install-{}-{label}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = Sandbox(dir);
        let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../../install.sh");
        s.write("repo/install.sh", &std::fs::read_to_string(script).unwrap());
        s.write("repo/scripts/fetch-corpora.sh", FETCH);
        s.write("bin/cargo", CARGO);
        for a in ASSETS {
            s.write(&format!("repo/assets/{a}"), "old");
        }
        s
    }

    fn write(&self, path: &str, text: &str) {
        let p = self.0.join(path);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, text).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn add_treebanks(&self) {
        for bank in ["ewt", "gum"] {
            for split in ["train", "dev", "test"] {
                let name = format!("repo/data/treebanks/{bank}/en_{bank}-ud-{split}.conllu");
                self.write(&name, "text");
            }
        }
    }

    /// Runs the installer; returns the commands it ran and the installed path.
    fn install(&self, args: &[&str]) -> (String, PathBuf) {
        let log = self.0.join("log");
        let path = format!("{}:/usr/bin:/bin", self.0.join("bin").display());
        let out = Command::new("bash")
            .arg(self.0.join("repo/install.sh"))
            .arg("--prefix")
            .arg(self.0.join("prefix"))
            .arg("--no-skill")
            .args(args)
            .env("HOME", self.0.join("home"))
            .env("PATH", path)
            .env("LOG", &log)
            .env_remove("VOICE_ANALYZER_HOME")
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let ran = std::fs::read_to_string(log).unwrap_or_default();
        (ran, self.0.join("prefix/bin/voice_analyzer"))
    }
}

fn is_link(p: &Path) -> bool {
    std::fs::symlink_metadata(p).unwrap().file_type().is_symlink()
}

#[test]
fn the_installed_command_survives_cargo_clean_unless_linked_on_purpose() {
    let s = Sandbox::new("copy");
    let (_, bin) = s.install(&[]);
    assert!(!is_link(&bin));
    std::fs::remove_dir_all(s.0.join("repo/target")).unwrap();
    assert!(Command::new(&bin).status().unwrap().success());

    let (_, bin) = s.install(&["--symlink"]);
    assert!(is_link(&bin));
}

#[test]
fn existing_background_assets_are_refreshed_and_the_tagger_is_kept() {
    let s = Sandbox::new("refresh");
    s.add_treebanks();
    let (ran, _) = s.install(&[]);
    assert!(ran.contains("build-background"), "{ran}");
    assert!(!ran.contains("train-tagger") && !ran.contains("fetch"), "{ran}");
}

#[test]
fn complete_assets_without_treebanks_are_used_as_they_are() {
    let (ran, _) = Sandbox::new("offline").install(&[]);
    assert!(!ran.contains("fetch") && !ran.contains("build-background"), "{ran}");
}

#[test]
fn a_missing_asset_is_generated() {
    for (asset, trains) in [("background_windows.json", false), ("tagger.bin", true)] {
        let s = Sandbox::new(asset);
        std::fs::remove_file(s.0.join("repo/assets").join(asset)).unwrap();
        let (ran, _) = s.install(&[]);
        assert!(ran.contains("fetch") && ran.contains("build-background"), "{asset}: {ran}");
        assert_eq!(ran.contains("train-tagger"), trains, "{asset}: {ran}");
    }
}
