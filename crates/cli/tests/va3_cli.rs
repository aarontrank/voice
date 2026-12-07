//! The contract an agent loop relies on: exit codes, flags and stored settings,
//! checked by running the built binary against a throwaway store.

use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

struct Temp(PathBuf);

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Temp {
    fn new(label: &str) -> Temp {
        let p = std::env::temp_dir().join(format!("va3-cli-{}-{label}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Temp(p)
    }

    fn store(&self) -> PathBuf {
        self.0.join("store")
    }

    fn file(&self, name: &str, body: impl AsRef<[u8]>) -> String {
        let p = self.0.join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, body).unwrap();
        p.to_string_lossy().into_owned()
    }

    fn run(&self, args: &[&str]) -> Output {
        self.run_with(args, "")
    }

    fn run_with(&self, args: &[&str], stdin: &str) -> Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_voice_analyzer"))
            .arg("--data-dir")
            .arg(self.store())
            .args(args)
            .env_remove("VOICE_PROFILE")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // A command that fails before reading stdin closes the pipe.
        let _ = child.stdin.take().unwrap().write_all(stdin.as_bytes());
        child.wait_with_output().unwrap()
    }

    fn ok(&self, args: &[&str]) -> String {
        let o = self.run(args);
        assert_eq!(code(&o), 0, "{args:?}: {}", err(&o));
        out(&o)
    }

    fn json(&self, args: &[&str]) -> Value {
        serde_json::from_str(&self.ok(args)).unwrap()
    }

    fn docs_in_profile(&self, name: &str) -> u64 {
        let p = self.store().join("profiles").join(name).join("profile.json");
        let v: Value = serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap();
        v["doc_count"].as_u64().unwrap()
    }
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap()
}
fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}
fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

const WHO: &[&str] = &["The keeper", "My neighbour", "An old sailor", "The baker", "Her brother"];
const DID: &[&str] = &["carried", "mended", "forgot", "painted", "borrowed", "counted", "sold"];
const WHAT: &[&str] = &["the lantern", "a torn sail", "two ladders", "the ledger", "a kettle"];
const WHY: &[&str] = &[
    "because the tide would not wait",
    "and nobody thought to ask why",
    "although the rain had already begun",
    "before the bells rang for supper",
    "while the rest of us argued about the price of rope",
    "",
];

/// About `words` words of invented prose that differs from seed to seed.
fn prose(seed: usize, words: usize) -> String {
    let mut text = String::new();
    let (mut n, mut i) = (0, seed * 7 + 1);
    while n < words {
        let s = format!(
            "{} {} {} {}",
            WHO[i % WHO.len()],
            DID[(i / 2 + seed) % DID.len()],
            WHAT[(i / 3) % WHAT.len()],
            WHY[(i * 5 + seed) % WHY.len()]
        );
        n += s.split_whitespace().count();
        text.push_str(s.trim_end());
        text.push_str(if i % 6 == 0 { ".\n\n" } else { ". " });
        i += 1;
    }
    text
}

/// Twelve documents of 1,600 words: ten tagged `story`, five tagged `letter`.
/// `story` has enough documents for a calibration of its own, `letter` does not.
fn scoreable(t: &Temp) {
    for i in 0..12 {
        t.file(&format!("corpus/d{i:02}.md"), format!("Tale {i}.\n\n{}", prose(i, 1600)));
    }
    let docs: Vec<Value> = (0..12)
        .map(|i| {
            let tags: &[&str] = match i {
                0..=6 => &["story"],
                7..=9 => &["story", "letter"],
                _ => &["letter"],
            };
            serde_json::json!({"path": format!("corpus/d{i:02}.md"), "tags": tags, "date": format!("{}-01-01", 2010 + i)})
        })
        .collect();
    let m = t.file("batch.json", serde_json::json!({ "documents": docs }).to_string());
    t.ok(&["-p", "a", "--batch", &m, "--quiet"]);
}

/// Four short documents dated 2010, 2011, 2022 and 2023.
fn dated(t: &Temp, profile: &str) {
    for (i, year) in [2010, 2011, 2022, 2023].iter().enumerate() {
        let f = t.file(&format!("{profile}-{year}.md"), prose(i, 200));
        t.ok(&["-p", profile, "-i", &f, "--date", &format!("{year}-06-01"), "--quiet"]);
    }
}

#[test]
fn analyze_exits_3_and_says_why_whenever_there_is_no_score() {
    let t = Temp::new("noscore");
    scoreable(&t);
    let draft = t.file("draft.md", prose(40, 300));

    let scored = t.run(&["-p", "a", "-a", &draft, "--threshold", "0"]);
    assert_eq!(code(&scored), 0, "{}", err(&scored));
    assert_eq!(code(&t.run(&["-p", "a", "-a", &draft, "--tag", "story", "--threshold", "0"])), 0);

    let o = t.run(&["-p", "a", "-a", &draft, "--tag", "letter", "--threshold", "0", "--json"]);
    assert_eq!(code(&o), 3, "a register without its own calibration has no score");
    let v: Value = serde_json::from_str(&out(&o)).unwrap();
    assert!(v["score"].is_null());
    let why = v["no_score_reason"].as_str().unwrap();
    assert!(why.contains("letter") && why.contains("--tag whole"), "{why}");
    let o = t.run(&["-p", "a", "-a", &draft, "--tag", "letter"]);
    assert_eq!(code(&o), 3);
    assert!(out(&o).contains(why), "{}", out(&o));

    // Nothing to judge is not a pass, even at a pass mark of 0.
    let o = t.run_with(&["-p", "a", "-a", "-", "--threshold", "0", "--json"], "\n\n");
    assert_eq!(code(&o), 3, "an empty draft has no score");
    assert!(out(&o).contains("no words"), "{}", out(&o));

    std::fs::remove_file(t.store().join("profiles/a/calibration.json")).unwrap();
    let o = t.run(&["-p", "a", "-a", &draft, "--threshold", "0", "--json"]);
    assert_eq!(code(&o), 3, "an uncalibrated profile has no score");
    assert!(out(&o).contains("run --rebuild"), "{}", out(&o));

    t.ok(&["--create", "empty"]);
    let o = t.run(&["-p", "empty", "-a", &draft]);
    assert_eq!(code(&o), 3, "an empty profile has no score");
    assert!(err(&o).contains("0 documents"), "{}", err(&o));

    dated(&t, "small");
    let o = t.run(&["-p", "small", "-a", &draft, "--json"]);
    assert_eq!(code(&o), 3);
    let v: Value = serde_json::from_str(&out(&o)).unwrap();
    assert!(v["no_score_reason"].as_str().unwrap().contains("4 documents"));
}

#[test]
fn a_mistyped_command_is_a_usage_error_not_a_failed_draft() {
    let t = Temp::new("usage");
    let draft = t.file("draft.md", prose(1, 200));
    assert_eq!(code(&t.run(&["-a", &draft, "--no-such-flag"])), 1);
    assert_eq!(code(&t.run(&["--help"])), 0);
    // Either of these would run the other action and exit 0 without scoring.
    for other in ["--rebuild", "--stats", "--list", "--ls-corpus"] {
        assert_eq!(code(&t.run(&["-a", &draft, other])), 1, "-a {other}");
    }
}

#[test]
fn a_rebuilt_date_window_outlives_ingest_forget_batch_and_rebuild() {
    let t = Temp::new("window");
    dated(&t, "w");
    assert_eq!(t.docs_in_profile("w"), 4);
    t.ok(&["-p", "w", "--rebuild", "--since", "2020-01-01"]);
    assert_eq!(t.docs_in_profile("w"), 2);

    let old = t.file("old.md", prose(11, 200));
    let o = t.run(&["-p", "w", "-i", &old, "--date", "2012-01-01"]);
    assert_eq!(t.docs_in_profile("w"), 2, "ingest keeps the window");
    assert!(err(&o).contains("2020-01-01"), "{}", err(&o));

    t.ok(&["-p", "w", "--forget", &t.0.join("w-2022.md").to_string_lossy()]);
    assert_eq!(t.docs_in_profile("w"), 1, "forget keeps the window");

    t.file("older.md", prose(12, 200));
    let m = t.file("b.json", r#"{"documents":[{"path":"older.md","date":"2013-01-01"}]}"#);
    t.ok(&["-p", "w", "--batch", &m, "--quiet"]);
    assert_eq!(t.docs_in_profile("w"), 1, "batch keeps the window");

    let said = t.ok(&["-p", "w", "--rebuild"]);
    assert_eq!(t.docs_in_profile("w"), 1, "a plain rebuild keeps the window");
    assert!(said.contains("2020-01-01") && said.contains("--all-dates"), "{said}");

    t.ok(&["-p", "w", "--rebuild", "--until", "2012-12-31"]);
    assert_eq!(t.docs_in_profile("w"), 3, "new dates replace the whole window");

    t.ok(&["-p", "w", "--rebuild", "--all-dates"]);
    assert_eq!(t.docs_in_profile("w"), 5);
    t.ok(&["-p", "w", "--rebuild"]);
    assert_eq!(t.docs_in_profile("w"), 5);
}

#[test]
fn the_window_survives_a_profile_file_cut_short_by_a_crash() {
    let t = Temp::new("lostwindow");
    dated(&t, "w");
    t.ok(&["-p", "w", "--rebuild", "--since", "2020-01-01"]);
    std::fs::write(t.store().join("profiles/w/profile.json"), "{").unwrap();
    t.ok(&["-p", "w", "--rebuild"]);
    assert_eq!(t.docs_in_profile("w"), 2);
}

#[test]
fn dates_are_refused_where_they_would_be_ignored() {
    let t = Temp::new("dates");
    dated(&t, "w");
    let draft = t.file("draft.md", prose(1, 200));
    for args in [["-a", &draft], ["-i", &draft]] {
        for flag in ["--since", "--until"] {
            let o = t.run(&["-p", "w", args[0], args[1], flag, "2020-01-01"]);
            assert_eq!(code(&o), 1, "{args:?} {flag}");
            assert!(err(&o).contains("--rebuild"), "{}", err(&o));
        }
    }
    let listed = t.json(&["-p", "w", "--ls-corpus", "--since", "2020-01-01", "--json"]);
    assert_eq!(listed.as_array().unwrap().len(), 2);
}

#[test]
fn ls_corpus_lists_only_the_tags_asked_for() {
    let t = Temp::new("lstag");
    for (i, tag) in ["essay", "letter", "letter,draft"].iter().enumerate() {
        let f = t.file(&format!("d{i}.md"), prose(i, 200));
        t.ok(&["-p", "w", "-i", &f, "--tag", tag, "--quiet"]);
    }
    let count = |tag: &str| {
        let args = ["-p", "w", "--ls-corpus", "--json", "--tag", tag];
        t.json(&args).as_array().unwrap().len()
    };
    assert_eq!((count("essay"), count("letter"), count("poem")), (1, 2, 0));
    assert_eq!(count("essay,draft"), 2, "either tag");
    assert_eq!(count("whole"), 3, "'whole' is every register, as elsewhere");
    assert!(t.ok(&["-p", "w", "--ls-corpus", "--tag", "poem"]).contains("no archived documents"));
}

/// A .docx with one stored (uncompressed) entry, which needs no zip library.
fn docx(text: &str) -> Vec<u8> {
    let name = b"word/document.xml";
    let body: String = text
        .split("\n\n")
        .map(|p| format!("<w:p><w:r><w:t>{}</w:t></w:r></w:p>", p.trim()))
        .collect();
    let xml = format!("<w:document xmlns:w=\"w\"><w:body>{body}</w:body></w:document>");
    let crc = !xml.bytes().fold(!0u32, |c, b| {
        (0..8).fold(c ^ b as u32, |c, _| (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg()))
    });
    let mut common = vec![20, 0, 0, 0, 0, 0, 0, 0, 0x21, 0];
    for n in [crc, xml.len() as u32, xml.len() as u32] {
        common.extend(n.to_le_bytes());
    }
    common.extend((name.len() as u16).to_le_bytes());
    common.extend([0, 0]);
    let mut z = b"PK\x03\x04".to_vec();
    z.extend(&common);
    z.extend(name);
    z.extend(xml.as_bytes());
    let dir = z.len() as u32;
    z.extend(b"PK\x01\x02\x14\x00");
    z.extend(&common);
    z.extend([0; 14]);
    z.extend(name);
    let dir_len = z.len() as u32 - dir;
    z.extend(b"PK\x05\x06\0\0\0\0\x01\0\x01\0");
    z.extend(dir_len.to_le_bytes());
    z.extend(dir.to_le_bytes());
    z.extend([0, 0]);
    z
}

#[test]
fn drafts_are_read_in_every_format_the_corpus_is() {
    let t = Temp::new("formats");
    dated(&t, "w");
    let text = prose(3, 220);
    let html: String = text.split("\n\n").map(|p| format!("<p class=\"body\">{p}</p>\n")).collect();
    let words = |v: &Value| v["words"].as_u64().unwrap();
    let analyze = |path: &str| -> Value {
        let o = t.run(&["-p", "w", "-a", path, "--json"]);
        serde_json::from_str(&out(&o)).unwrap_or_else(|_| panic!("{path}: {}", err(&o)))
    };
    let plain = t.file("d.txt", &text);
    let want = words(&analyze(&plain));
    let html = t.file("d.html", html);
    let word = t.file("d.docx", docx(&text));
    let unknown = t.file("d.draft", &text);
    let bare = t.file("draft", &text);
    for f in [&html, &word, &unknown, &bare] {
        assert_eq!(words(&analyze(f)), want, "{f}");
    }
    let piped = t.run_with(&["-p", "w", "-a", "-", "--json"], &text);
    assert_eq!(words(&serde_json::from_str(&out(&piped)).unwrap()), want);

    let both = t.json(&["-p", "w", "--compare", &html, &word, "--json"]);
    for c in both["candidates"].as_array().unwrap() {
        assert_eq!(words(c), want);
    }
    let explained = |f: &str| t.json(&["-p", "w", "--explain", "sent_len_mean", "-a", f, "--json"]);
    assert_eq!(explained(&word), explained(&plain));

    let rtf = t.file("d.rtf", "{\\rtf1 words}");
    let o = t.run(&["-p", "w", "-a", &rtf]);
    assert_eq!(code(&o), 1, "a known format that cannot be read is not plain text");
    assert!(err(&o).contains("textutil"), "{}", err(&o));
}

#[test]
fn stats_and_explain_follow_the_register_and_stay_small() {
    let t = Temp::new("stats");
    scoreable(&t);
    let whole = t.json(&["-p", "a", "--stats", "--json"]);
    let story = t.json(&["-p", "a", "--stats", "--json", "--tag", "story"]);
    assert_eq!(whole["profile"]["doc_count"], 12);
    assert_eq!(story["profile"]["doc_count"], 10);
    assert_eq!(story["register_used"], "story");
    assert_ne!(whole["profile"]["features"], story["profile"]["features"]);
    assert_eq!(whole["calibration"]["usable"], true);
    assert_eq!(story["calibration"]["usable"], true);
    assert_ne!(whole["calibration"], story["calibration"]);

    let letter = t.json(&["-p", "a", "--stats", "--json", "--tag", "letter"]);
    assert_eq!(letter["profile"]["doc_count"], 5);
    assert!(letter["calibration"].is_null(), "never another register's numbers");
    assert!(t.ok(&["-p", "a", "--stats", "--tag", "letter"]).contains("no usable calibration"));
    assert_eq!(code(&t.run(&["-p", "a", "--stats", "--tag", "poem"])), 1);

    let explain = |extra: &[&str]| {
        t.json(&[&["-p", "a", "--explain", "rhythm", "--json"], extra].concat())["features"].clone()
    };
    let (e_whole, e_story) = (explain(&[]), explain(&["--tag", "story"]));
    assert_ne!(e_whole, e_story);

    t.ok(&["-p", "a", "--default-register", "story"]);
    assert_eq!(t.json(&["-p", "a", "--stats", "--json"])["profile"]["doc_count"], 10);
    assert_eq!(explain(&[]), e_story);
    assert_eq!(explain(&["--tag", "whole"]), e_whole);

    let small = t.ok(&["-p", "a", "--stats", "--json", "--tag", "whole"]);
    assert!(small.len() < 60_000, "{} bytes", small.len());
    assert!(small.contains("sent_len_mean") && !small.contains("\"fw:"));
    let full = t.ok(&["-p", "a", "--stats", "--json", "--tag", "whole", "--full"]);
    assert!(full.contains("\"fw:the\""));

    // No story is in this window, so the stored default names nothing.
    t.ok(&["-p", "a", "--rebuild", "--since", "2020-01-01"]);
    let o = t.run(&["-p", "a", "--stats", "--json"]);
    assert_eq!(code(&o), 0, "{}", err(&o));
    assert!(err(&o).contains("--default-register"), "{}", err(&o));
    let draft = t.file("draft.md", prose(40, 300));
    let o = t.run(&["-p", "a", "-a", &draft]);
    assert_eq!(code(&o), 1, "a score must not quietly change what it compares with");
    assert!(err(&o).contains("--default-register"), "{}", err(&o));
}

#[test]
fn exemplars_prints_the_passage_about_the_same_thing() {
    let t = Temp::new("exemplars");
    dated(&t, "w");
    let bees = format!(
        "{}\n\nThe hive by the orchard wall \u{2014} my grandfather\u{2019}s \u{2014} went quiet in \
         March. A hive does not fail all at once. The queen slows, the bees drift, and the honey \
         sits uncapped in the frames. {}",
        prose(5, 160),
        prose(6, 120).replace("\n\n", " ")
    );
    let f = t.file("bees.md", bees);
    t.ok(&["-p", "w", "-i", &f, "--title", "On Bees", "--date", "2024-03-01", "--quiet"]);
    let draft = t.file("note.md", "Why do bees abandon a hive? Notes on queens and honey.");

    let v = t.json(&["-p", "w", "--exemplars", &draft, "--n", "1", "--json"]);
    let p = &v["passages"][0];
    assert_eq!(v["passages"].as_array().unwrap().len(), 1);
    assert_eq!(p["title"], "On Bees");
    assert_eq!(p["date"], "2024-03-01");
    let text = p["text"].as_str().unwrap();
    assert!(text.contains("wall \u{2014} my grandfather\u{2019}s"), "{text}");
    let n = text.split_whitespace().filter(|w| w.contains(char::is_alphanumeric)).count() as u64;
    assert_eq!(p["words"].as_u64().unwrap(), n);

    let o = t.run_with(&["-p", "w", "--exemplars", "-"], "Why do bees abandon a hive?");
    assert_eq!(code(&o), 0);
    assert!(out(&o).contains("On Bees") && out(&o).contains("2024-03-01"), "{}", out(&o));

    let o = t.run_with(&["-p", "w", "--exemplars", "-"], "Quantum chromodynamics.");
    assert_eq!(code(&o), 0);
    assert!(out(&o).contains("no passage"), "{}", out(&o));
    assert_eq!(code(&t.run_with(&["-p", "w", "--exemplars", "-"], " \n")), 1);
    assert_eq!(code(&t.run(&["-p", "w", "--exemplars", &draft, "--n", "0"])), 1);
    assert_eq!(code(&t.run(&["-p", "w", "--exemplars", &draft, "--tag", "poem"])), 1);
}

/// The PID of a process that has already exited.
fn dead_pid() -> u32 {
    let mut c = Command::new("true").spawn().unwrap();
    c.wait().unwrap();
    c.id()
}

fn lock(t: &Temp, name: &str, pid: impl std::fmt::Display) -> PathBuf {
    let p = t.store().join(format!("{name}.writer-lock"));
    std::fs::write(&p, format!("{pid}\n")).unwrap();
    p
}

#[test]
fn a_dead_writers_lock_is_taken_over_and_a_live_one_is_not() {
    let t = Temp::new("lock");
    dated(&t, "w");
    let held = lock(&t, "w", std::process::id());
    let o = t.run(&["-p", "w", "--rebuild"]);
    assert_eq!(code(&o), 1, "this test process is alive and holds the lock");
    assert!(held.exists());

    // Between creating the file and writing its PID, a writer is alive too.
    lock(&t, "w", "");
    assert_eq!(code(&t.run(&["-p", "w", "--rebuild"])), 1);

    let pid = dead_pid();
    lock(&t, "w", pid);
    let o = t.run(&["-p", "w", "--rebuild"]);
    assert_eq!(code(&o), 0, "{}", err(&o));
    assert!(err(&o).contains(&pid.to_string()), "{}", err(&o));
    assert!(!held.exists());

    lock(&t, "w", dead_pid());
    let journal = t.store().join("w.batch-journal.json");
    std::fs::write(&journal, "{}").unwrap();
    assert_eq!(code(&t.run(&["-p", "w", "--rebuild"])), 1, "an unfinished batch still blocks");
}

/// An ingest killed after archiving a document but before saving its vector.
fn interrupt_an_ingest(t: &Temp, seed: usize) -> String {
    let vectors = t.store().join("profiles/w/vectors.bin");
    let before = std::fs::read(&vectors).unwrap();
    let f = t.file(&format!("interrupted{seed}.md"), prose(seed, 200));
    t.ok(&["-p", "w", "-i", &f, "--quiet"]);
    std::fs::write(&vectors, before).unwrap();
    lock(t, "w", dead_pid());
    f
}

fn rows(t: &Temp) -> u32 {
    let v = std::fs::read(t.store().join("profiles/w/vectors.bin")).unwrap();
    u32::from_le_bytes(v[20..24].try_into().unwrap())
}

#[test]
fn taking_over_from_a_crashed_writer_repairs_what_it_left() {
    let t = Temp::new("repair");
    dated(&t, "w");
    let f = interrupt_an_ingest(&t, 21);
    t.ok(&["-p", "w", "-i", &f, "--quiet"]);
    assert_eq!(rows(&t), 5, "repeating the interrupted ingest");

    interrupt_an_ingest(&t, 22);
    t.ok(&["-p", "w", "--default-register", "whole"]);
    assert_eq!(rows(&t), 6, "any other write");

    let f = interrupt_an_ingest(&t, 23);
    let m = t.file("same.json", serde_json::json!({"documents": [{"path": f}]}).to_string());
    t.ok(&["-p", "w", "--batch", &m, "--quiet"]);
    assert_eq!(rows(&t), 7, "a batch");
    t.ok(&["-p", "w", "--stats"]);

    let f = interrupt_an_ingest(&t, 24);
    assert_eq!(code(&t.run(&["--create", "w"])), 1, "already exists");
    assert_eq!(rows(&t), 7, "a command that fails repairs nothing");
    t.ok(&["-p", "w", "-i", &f, "--quiet"]);
    assert_eq!(rows(&t), 8, "so the next one still does");
    let said = t.run(&["-p", "w", "-i", &f, "--quiet"]);
    assert!(!err(&said).contains("from its archive"), "{}", err(&said));
}

#[test]
fn rebuild_all_reports_every_profile_and_continues_past_a_failure() {
    let t = Temp::new("all");
    for p in ["one", "three", "two"] {
        dated(&t, p);
    }
    let said = t.ok(&["--rebuild", "--all"]);
    for p in ["one", "three", "two"] {
        assert!(said.contains(&format!("{p}: rebuilt 4 vectors")), "{said}");
    }
    let raw = t.store().join("profiles/three/corpus/raw");
    for e in std::fs::read_dir(raw).unwrap() {
        std::fs::remove_file(e.unwrap().path()).unwrap();
    }
    let o = t.run(&["--rebuild", "--all"]);
    assert_eq!(code(&o), 1);
    assert!(err(&o).contains("three:"), "{}", err(&o));
    assert!(out(&o).contains("one: rebuilt") && out(&o).contains("two: rebuilt"), "{}", out(&o));
    assert_eq!(code(&t.run(&["--rebuild", "--all", "--since", "2020-01-01"])), 1);
    assert_eq!(code(&t.run(&["--all"])), 1);
    assert!(Path::new(&t.store()).exists());
}

fn files(t: &Temp, dir: &str, n: std::ops::Range<usize>, extra: &str) -> String {
    for i in n {
        t.file(&format!("{dir}/b{i:02}.md"), format!("{}\n\n{extra}", prose(i + 60, 900)));
    }
    t.0.join(dir).to_string_lossy().into_owned()
}

fn read_json(p: PathBuf) -> Value {
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

#[test]
fn a_background_of_your_own_gets_passages_and_drafts_and_can_be_added_to() {
    let t = Temp::new("background");
    scoreable(&t);
    let first = files(&t, "first", 0..12, "Quokkas dance. Quokkas dance. Pickled herring.");
    let second = files(&t, "second", 12..24, "Pickled herring.");
    let saved = || read_json(t.store().join("background/stats.json"));
    let count = |phrase: &str| {
        let s = saved();
        let c = s["common"].as_array().unwrap().iter().find(|c| c[0] == phrase).cloned();
        c.map(|c| c[1].as_u64().unwrap())
    };

    let said = t.ok(&["--build-background", &first]);
    assert!(said.contains("--rebuild --all"), "{said}");
    let a = t.json(&["--background-stats", "--json"]);
    assert_eq!((a["docs"].as_u64(), a["machine_drafts"].as_u64()), (Some(12), Some(4)));
    assert_eq!(a["impostor_pool"], 16);
    let passages = a["passages"].as_u64().unwrap();
    assert!(passages > 100, "{a}");
    assert_eq!(count("quokkas dance"), Some(24));
    assert_eq!(count("pickled herring"), None, "12 uses are too few to be common");

    let draft = t.file("draft.md", prose(40, 300));
    let o = t.run(&["-p", "a", "-a", &draft]);
    assert_eq!(code(&o), 4, "calibrated against another background");
    assert!(err(&o).contains("'a'") && err(&o).contains("--rebuild"), "{}", err(&o));
    t.ok(&["--rebuild", "--all"]);

    t.ok(&["--add-background", &second]);
    let b = t.json(&["--background-stats", "--json"]);
    assert_eq!((b["docs"].as_u64(), b["machine_drafts"].as_u64()), (Some(24), Some(8)));
    assert!(b["words"].as_u64().unwrap() > a["words"].as_u64().unwrap() * 19 / 10);
    assert!(b["passages"].as_u64().unwrap() >= passages);
    assert_eq!(count("quokkas dance"), Some(24), "what the first files used is kept");
    assert_eq!(count("pickled herring"), Some(24), "and added to what the second ones use");
    let windows = read_json(t.store().join("background/windows.json"));
    for (from, to) in [(0, 12), (12, 24), (24, 72)] {
        let of = |m: &&Value| (from..to).contains(&m["source"].as_u64().unwrap());
        assert!(windows.as_array().unwrap().iter().filter(of).count() > 20, "{from}..{to}");
    }

    let short = t.file("short/note.md", "Too short to use.");
    let short = Path::new(&short).parent().unwrap().to_str().unwrap();
    let before = saved();
    for flag in ["--build-background", "--add-background"] {
        assert_eq!(code(&t.run(&[flag, short])), 1, "{flag}");
    }
    assert_eq!(saved(), before, "nothing usable replaces nothing");

    // A save cut short leaves files that do not belong together.
    let pool = t.store().join("background/windows.json");
    let whole = std::fs::read(&pool).unwrap();
    std::fs::write(&pool, "[]").unwrap();
    let o = t.run(&["--background-stats"]);
    assert_eq!(code(&o), 4);
    assert!(err(&o).contains("--build-background"), "{}", err(&o));
    std::fs::write(&pool, whole).unwrap();

    // Another version's background cannot be added to, or repaired by --rebuild.
    let mut old = saved();
    old["schema_version"] = 1.into();
    std::fs::write(t.store().join("background/stats.json"), old.to_string()).unwrap();
    for args in [["--add-background", &second], ["--background-stats", "--json"]] {
        let o = t.run(&args);
        assert_eq!(code(&o), 4, "{args:?}");
        assert!(err(&o).contains("--build-background"), "{}", err(&o));
    }
    assert_eq!(saved(), old);
    t.ok(&["--build-background", &first]);

    // Nor can one saved before passages were kept: these files would be the only ones with any.
    std::fs::remove_file(t.store().join("background/windows.json")).unwrap();
    let o = t.run(&["--add-background", &second]);
    assert_eq!(code(&o), 4);
    assert!(err(&o).contains("--build-background"), "{}", err(&o));
}

#[test]
fn the_pass_mark_shown_is_the_one_for_the_drafts_length() {
    let t = Temp::new("marks");
    scoreable(&t);
    let stats = t.json(&["-p", "a", "--stats", "--json"]);
    let marks = stats["calibration"]["pass_marks"].as_array().unwrap().clone();
    assert_eq!(marks.len(), 5, "{marks:?}");
    assert_eq!((&marks[0]["words"], &marks[4]["words"]), (&100.into(), &1600.into()));
    let letter = t.json(&["-p", "a", "--stats", "--json"])["profile"]["tags"][0].clone();
    assert_eq!((&letter["tag"], &letter["register_ready"]), (&"letter".into(), &false.into()));
    let text = t.ok(&["-p", "a", "--stats"]);
    assert!(text.contains(&format!("{} at 100 words", marks[0]["pass_mark"])), "{text}");

    for (words, mark) in [(60, &marks[0]), (1700, &marks[4])] {
        let draft = t.file("draft.md", prose(40, words));
        let o = t.run(&["-p", "a", "-a", &draft, "--threshold", "0", "--json"]);
        let v: Value = serde_json::from_str(&out(&o)).unwrap();
        assert_eq!(v["threshold"], 0);
        assert_eq!(v["pass_mark"], mark["pass_mark"], "{words}");
        assert_eq!(v["calibration"]["recommended_threshold"], mark["pass_mark"], "{words}");
        let said = out(&t.run(&["-p", "a", "-a", &draft]));
        let want = format!("pass mark {} for {} words", mark["pass_mark"], v["words"]);
        assert!(said.replace(',', "").contains(&want), "{want}: {said}");
        let said = out(&t.run(&["-p", "a", "-a", &draft, "--threshold", "0"]));
        assert!(said.contains("threshold 0"), "{said}");

        let e = t.json(&["-p", "a", "-a", &draft, "--explain", "rhythm", "--json"]);
        for f in e["features"].as_array().unwrap() {
            let d = v["top_deviations"].as_array().unwrap();
            let d = d.iter().find(|d| d["feature"] == f["feature"]).unwrap();
            assert_eq!(f["author_mean"], d["author_mean"], "{words} {f}");
            assert_eq!(f["author_p90"], d["author_range"][1], "{words} {f}");
        }
    }
}

/// Text that shares no run of words with any other seed.
fn unique(seed: u64, words: usize) -> String {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut text = String::new();
    for i in 1..=words {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let syllables = ["ba", "ke", "lo", "mi", "nu", "ra", "se", "to"];
        (0..4).for_each(|k| text.push_str(syllables[(x >> (8 * k)) as usize % 8]));
        text.push_str(if i % 12 == 0 { ". " } else { " " });
    }
    text
}

#[test]
fn revising_an_archived_piece_is_not_copying() {
    let t = Temp::new("revises");
    scoreable(&t);
    let piece = t.file("piece.md", unique(1, 600));
    let other = t.file("other.md", unique(2, 600));
    t.ok(&["-p", "a", "-i", &piece, &other, "--quiet"]);
    let draft = t.file("draft.md", format!("{}\n\n{}", unique(1, 600), unique(3, 60)));
    let check = |extra: &[&str]| -> Value {
        let o = t.run(&[&["-p", "a", "-a", &draft, "--json"], extra].concat());
        serde_json::from_str(&out(&o)).unwrap_or_else(|_| panic!("{extra:?}: {}", err(&o)))
    };
    assert_eq!(check(&[])["verbatim"]["capped"], true);
    assert!(out(&t.run(&["-p", "a", "-a", &draft])).contains("--revises"));
    assert_eq!(check(&["--revises", &other])["verbatim"]["capped"], true, "only the named one");

    let by_path = check(&["--revises", &piece]);
    assert_eq!(by_path["verbatim"]["matched"], 0);
    let sha = by_path["revises"][0].as_str().unwrap();
    assert_eq!(check(&["--revises", &sha[..10]])["verbatim"]["matched"], 0);
    let both = t.json(&["-p", "a", "--compare", &draft, &draft, "--revises", &piece, "--json"]);
    assert_eq!(both["candidates"][0]["copy_penalty"], 0);

    assert_eq!(code(&t.run(&["-p", "a", "-a", &draft, "--revises", "nothing-like-it"])), 1);
    let bundle = t.0.join("a.vaprof").to_string_lossy().into_owned();
    t.ok(&["-p", "a", "--export", &bundle]);
    t.ok(&["-p", "b", "--import", &bundle]);
    let o = t.run(&["-p", "b", "-a", &draft, "--revises", &sha[..10]]);
    assert_eq!(code(&o), 1);
    assert!(err(&o).contains("--with-corpus"), "{}", err(&o));
    assert_eq!(code(&t.run(&["-p", "a", "--stats", "--revises", &piece])), 1, "ignored there");
    assert_eq!(
        code(&t.run(&["-p", "a", "-a", &draft, "--explain", "rhythm", "--revises", &piece])),
        1,
        "and there"
    );
}

#[test]
fn near_duplicates_are_listed_with_how_to_drop_them() {
    let t = Temp::new("neardup");
    dated(&t, "w");
    let a = t.file("early.md", unique(5, 400));
    let b = t.file("late.md", format!("{}\n\n{}", unique(5, 400), unique(6, 40)));
    t.ok(&["-p", "w", "-i", &a, &b, "--quiet"]);
    let v = t.json(&["-p", "w", "--stats", "--json"]);
    let sets = v["profile"]["near_duplicate_sets"].as_array().unwrap();
    let pair = sets.iter().find(|s| s.as_array().unwrap().len() == 2).unwrap();
    let text = t.ok(&["-p", "w", "--stats"]);
    for want in ["early", "late", "--forget", &pair[0].as_str().unwrap()[..10]] {
        assert!(text.contains(want), "{want}: {text}");
    }
}

#[test]
fn a_calibration_from_another_version_exits_4() {
    let t = Temp::new("stale");
    scoreable(&t);
    let draft = t.file("draft.md", prose(40, 300));
    let cal = t.store().join("profiles/a/calibration.json");
    let mut stale = read_json(cal.clone());
    stale["input_fingerprint"] = "".into();
    for old in [stale.to_string(), r#"{"main":{"auc":0.9}}"#.into()] {
        std::fs::write(&cal, old).unwrap();
        for args in [&["-a", &draft][..], &["--stats"], &["--compare", &draft, &draft]] {
            let o = t.run(&[&["-p", "a"], args].concat());
            assert_eq!(code(&o), 4, "{args:?}: {}", err(&o));
            assert!(err(&o).contains("--rebuild"), "{}", err(&o));
        }
    }
    t.ok(&["-p", "a", "--rebuild"]);
    t.ok(&["-p", "a", "--stats"]);
}

#[test]
fn registers_and_group_evaluation_keep_to_the_date_window() {
    let t = Temp::new("windowed");
    for name in ["one", "two"] {
        let docs: Vec<Value> = (0..8)
            .map(|i| {
                let f = t.file(&format!("{name}{i}.md"), prose(i + name.len() * 9, 1100) + name);
                let (group, year) = if i < 4 { ("early", 2010) } else { ("late", 2020) };
                serde_json::json!({"path": f, "tags": ["story"], "group": group, "date": format!("{year}-01-01")})
            })
            .collect();
        let m = t.file("b.json", serde_json::json!({ "documents": docs }).to_string());
        t.ok(&["-p", name, "--batch", &m, "--quiet"]);
    }
    let story = || t.json(&["-p", "one", "--stats", "--json"])["profile"]["tags"][0].clone();
    assert_eq!(story()["register_ready"], true);
    t.ok(&["-p", "one", "--rebuild", "--since", "2015-01-01"]);
    assert_eq!((&story()["docs"], &story()["register_ready"]), (&4.into(), &false.into()));

    let e = t.json(&["-p", "one", "--evaluate-groups", "--against", "two"]);
    let books: Vec<_> = e["books"].as_array().unwrap().iter().map(|b| (&b["author"], &b["group"])).collect();
    assert_eq!(books.len(), 3, "the early group of 'one' is outside its window: {books:?}");
}

#[test]
fn reports_print_contractions_whole_and_describe_every_redraw() {
    let t = Temp::new("wording");
    let dir = files(&t, "reading", 0..12, &"It's cold. ".repeat(40));
    t.ok(&["--build-background", &dir]);
    scoreable(&t);
    let apart = t.file("apart.md", prose(30, 200) + "It was the baker's, and cold.");
    t.ok(&["-p", "a", "-i", &apart, "--quiet"]);
    let text = t.ok(&["-p", "a", "--stats"]);
    let never = text.split("NEVER USED").nth(1).unwrap().lines().nth(1).unwrap();
    assert!(never.contains("it's") && !never.contains("it 's"), "{never}");

    let draft = t.file("draft.md", prose(40, 300));
    let text = out(&t.run(&["-p", "a", "-a", &draft, "--verify"]));
    assert!(text.contains("5 redraws") && !text.contains("both draws"), "{text}");
}
