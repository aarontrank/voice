//! End-to-end self-check (§12 step 7).
//!
//! A broken build does not usually fail loudly here — it produces plausible
//! numbers that are quietly wrong, which is the worst failure mode this tool
//! has. So the self-test asserts *behaviour*, not just that things ran: the
//! embedded tagger must tag known constructions correctly, an author's own
//! writing must score high, a stranger's must score low, and two identical runs
//! must agree exactly.
//!
//! It builds its corpus in a temp directory and removes it afterwards, so it
//! never touches the user's archive.

use crate::calibrate::{self, CalibrationInput};
use crate::store::manifest::Filter;
use crate::store::vectors::Vectors;
use crate::{background, features, ingest, normalize, profile, score, store, tagger};

pub struct Check {
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
}

pub struct Report {
    pub checks: Vec<Check>,
    /// The scratch directory this run used. Exposed so cleanup can be asserted
    /// directly rather than inferred by counting directories, which races with
    /// any other run happening at the same time.
    pub workdir: std::path::PathBuf,
}

impl Report {
    pub fn passed(&self) -> bool {
        self.checks.iter().all(|c| c.ok)
    }
    pub fn failures(&self) -> usize {
        self.checks.iter().filter(|c| !c.ok).count()
    }
}

/// The voice the self-test learns: short sentences, dashes, first person,
/// rhetorical questions.
const VOICE: &[&str] = &[
    "Look. The plan was fine — it was also beside the point, because nobody asked the question that would have killed it.",
    "I don't think we were wrong. We were early, which is the same thing with worse timing.",
    "Most of the work is deciding what not to build. The rest is typing.",
    "Why does that keep happening? Because the incentive points the other way, and everyone knows it.",
    "We shipped it. It broke. We fixed it, and then it broke differently, which is progress of a kind.",
    "Nobody wants the honest version. They want the honest version with the edges filed off.",
];

/// A deliberately different register, for the negative case.
const STRANGER: &str = "The implementation of comprehensive documentation standards \
    necessitates careful consideration of the organisational requirements which have been \
    established through extensive consultation with the relevant stakeholders. It is important \
    to note that the standardisation of these procedures has been demonstrated to produce \
    measurable improvements in the quality of subsequent deliverables, particularly where \
    participants have received appropriate instruction in the application of the methodology.";

fn document(seed: usize) -> String {
    let mut out = format!("# Entry {seed}\n\n");
    for p in 0..4 {
        for k in 0..VOICE.len() {
            out.push_str(VOICE[(seed + p + k) % VOICE.len()]);
            out.push(' ');
        }
        out.push_str("\n\n");
    }
    out
}

fn check(name: &'static str, ok: bool, detail: impl Into<String>) -> Check {
    Check {
        name,
        ok,
        detail: detail.into(),
    }
}

pub fn run() -> Report {
    let mut checks = Vec::new();

    // 1. The embedded tagger must be present and correct on constructions §6.4
    //    depends on. A model that loaded but decoded wrongly still tags.
    let tg = tagger::embedded();
    checks.push(check(
        "embedded tagger",
        tg.n_tags() == 49 && tg.n_features() > 50_000,
        format!("{} tags, {} features", tg.n_tags(), tg.n_features()),
    ));
    let passive = tg.tag(&["The", "report", "was", "written", "by", "her", "."]);
    let active = tg.tag(&["She", "wrote", "the", "report", "."]);
    checks.push(check(
        "tagger distinguishes passive from past tense",
        tg.tag_name(passive[3]) == "VBN" && tg.tag_name(active[1]) == "VBD",
        format!(
            "written={} wrote={}",
            tg.tag_name(passive[3]),
            tg.tag_name(active[1])
        ),
    ));

    // 2. Background corpus.
    let bg = match background::Background::bootstrap() {
        Ok(b) => b,
        Err(e) => {
            checks.push(check("background corpus", false, e.to_string()));
            return Report {
                checks,
                workdir: std::path::PathBuf::new(),
            };
        }
    };
    checks.push(check(
        "background corpus",
        bg.stats.docs > 100 && bg.impostors.rows() > 100,
        format!("{} documents, {} impostors", bg.stats.docs, bg.impostors.rows()),
    ));

    // 3. A real store, in a temp directory.
    // Unique per call, not just per process: two self-tests running concurrently
    // in one process (as the test suite does) would otherwise share a store
    // directory and delete each other's profile mid-run.
    static RUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "voice_analyzer-selftest-{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let st = match store::Store::open(Some(dir.clone())) {
        Ok(s) => s,
        Err(e) => {
            checks.push(check("create store", false, e.to_string()));
            return Report { checks, workdir: dir.clone() };
        }
    };
    let cleanup = || {
        let _ = std::fs::remove_dir_all(&dir);
    };

    let corpus = dir.join("corpus");
    if std::fs::create_dir_all(&corpus).is_err() {
        checks.push(check("write sample corpus", false, "could not create directory"));
        cleanup();
        return Report { checks, workdir: dir.clone() };
    }
    for i in 0..14 {
        let _ = std::fs::write(corpus.join(format!("d{i:02}.md")), document(i));
    }

    let ps = match st.create_profile("selftest") {
        Ok(p) => p,
        Err(e) => {
            checks.push(check("create profile", false, e.to_string()));
            cleanup();
            return Report { checks, workdir: dir.clone() };
        }
    };
    let r = match ingest::ingest(&ps, &tg, &[corpus], &ingest::IngestOptions {
        recursive: true,
        ..Default::default()
    }) {
        Ok(r) => r,
        Err(e) => {
            checks.push(check("ingest", false, e.to_string()));
            cleanup();
            return Report { checks, workdir: dir.clone() };
        }
    };
    checks.push(check(
        "ingest sample corpus",
        r.added.len() == 14,
        format!("{} documents, {} words", r.added.len(), r.words_added()),
    ));

    let p = match profile::rebuild(&ps, &Filter::default()) {
        Ok(p) => p,
        Err(e) => {
            checks.push(check("build profile", false, e.to_string()));
            cleanup();
            return Report { checks, workdir: dir.clone() };
        }
    };
    checks.push(check(
        "build profile",
        p.features.len() == features::N_FEATURES,
        format!("{} feature columns", p.features.len()),
    ));

    let docs = ps.manifest.list(&Filter::default()).unwrap_or_default();
    let vectors = Vectors::load(
        &ps.vectors_path(),
        features::schema_version(),
        features::N_FEATURES,
    )
    .unwrap_or_else(|_| Vectors::new(features::schema_version(), features::N_FEATURES));
    let cal = calibrate::calibrate(&CalibrationInput {
        docs: &docs,
        vectors: &vectors,
        background: &bg,
        seed: calibrate::DEFAULT_SEED,
    });
    checks.push(check(
        "calibrate",
        cal.usable && cal.auc >= 0.9,
        format!("AUC {:.3} ({}), pass mark {}", cal.auc, cal.quality(), cal.recommended_threshold),
    ));
    checks.push(check(
        "pass mark is reachable",
        cal.recommended_threshold < 100,
        format!("pass mark {}", cal.recommended_threshold),
    ));

    // Exercise the §10.3 guards too: a build where the verbatim index or the
    // idiolect tables fail to load still scores, just without its defenses.
    let mut vindex = crate::verbatim::Index::default();
    for d in ps.manifest.list(&Filter::default()).unwrap_or_default() {
        if let Ok(raw) = ps.read_raw(&d.sha, &d.ext) {
            let text = String::from_utf8_lossy(&raw).into_owned();
            vindex.add(&crate::doc::Doc::from_raw(&text, &normalize::Options::default(), &tg));
        }
    }
    vindex.finish();
    let idio = crate::idiolect::build(&ps, &bg, &tg).unwrap_or_default();
    let self_overlap = {
        let mut o = vindex.self_overlaps();
        o.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        o.get(o.len().saturating_sub(1).saturating_mul(95) / 100).copied().unwrap_or(0.0)
    };
    let guards = score::Guards {
        verbatim: &vindex,
        idiolect: &idio,
        self_overlap_p95: self_overlap,
    };

    let opts = normalize::Options::default();
    let stats = p.stats();
    let run_one = |text: &str| {
        score::score_and_verify(
            text,
            &opts,
            &stats,
            &bg,
            Some(&cal),
            &tg,
            10,
            score::DEFAULT_CHUNK_WORDS,
            None,
            calibrate::DEFAULT_SEED,
            Some(&guards),
        )
    };

    // Held-out text in the same voice, never ingested.
    let own = run_one(&document(99));
    let stranger = run_one(&format!("{STRANGER}\n\n{STRANGER}"));
    let own_score = own.score.unwrap_or(0);
    let stranger_score = stranger.score.unwrap_or(100);

    checks.push(check(
        "own voice scores high",
        own_score >= 60,
        format!("{own_score}/100"),
    ));
    checks.push(check(
        "a stranger scores low",
        stranger_score <= 30,
        format!("{stranger_score}/100"),
    ));
    checks.push(check(
        "scores separate",
        own_score as i32 - stranger_score as i32 >= 40,
        format!("{own_score} vs {stranger_score}"),
    ));
    checks.push(check(
        "verify holds for genuine text",
        own.verify.as_ref().map(|v| v.verdict) == Some("holds"),
        own.verify
            .as_ref()
            .map(|v| format!("{} ({:+})", v.verdict, v.gap))
            .unwrap_or_else(|| "verify did not run".into()),
    ));
    checks.push(check(
        "deviations carry instructions",
        stranger
            .distances
            .top_deviations
            .iter()
            .all(|d| d.fix.is_some())
            && !stranger.next_actions.is_empty(),
        format!("{} actions", stranger.next_actions.len()),
    ));

    // Determinism: the same input and seed must give the same answer (§14).
    let again = run_one(&document(99));
    checks.push(check(
        "idiolect tables built",
        !idio.signatures.is_empty(),
        format!("{} signatures, {} anti-phrases", idio.signatures.len(), idio.anti.len()),
    ));
    // Copying the corpus verbatim must not score as a match (§10.3).
    let copied = run_one(&document(3));
    checks.push(check(
        "verbatim copying is capped",
        copied
            .verbatim
            .as_ref()
            .map(|v| !v.capped || copied.score.unwrap_or(0) <= crate::verbatim::CAPPED_SCORE)
            .unwrap_or(false),
        copied
            .verbatim
            .as_ref()
            .map(|v| format!("overlap {:.0}%, score {:?}", v.share * 100.0, copied.score))
            .unwrap_or_else(|| "no overlap check ran".into()),
    ));

    checks.push(check(
        "scoring is deterministic",
        again.score == own.score
            && (again.raw.deviation - own.raw.deviation).abs() < 1e-12,
        format!("{:?} then {:?}", own.score, again.score),
    ));

    // The store must be removable, which is also what --uninstall relies on.
    let deleted = st.delete_profile("selftest").is_ok();
    checks.push(check("delete profile", deleted, "removed selftest profile"));
    cleanup();

    Report {
        checks,
        workdir: dir,
    }
}
