//! voice_analyzer CLI (§3).
//!
//! This binary owns exit codes, printing, and argument parsing; all logic lives
//! in `voice_analyzer_core` (§13.8).

use clap::Parser;
use std::path::PathBuf;
use std::process::ExitCode;
use voice_analyzer_core::error::Error;
use voice_analyzer_core::store::manifest::Filter;
use voice_analyzer_core::{
    background, calibrate, features, ingest, normalize, profile, score, store, tagger,
};

mod report;

/// Exit codes are a contract the agent loop depends on (§10.1), not decoration.
const EXIT_OK: u8 = 0;
const EXIT_USAGE: u8 = 1;
const EXIT_THRESHOLD: u8 = 2;
const EXIT_BELOW_FLOOR: u8 = 3;
const EXIT_SCHEMA: u8 = 4;

#[derive(Parser, Debug)]
#[command(
    name = "voice_analyzer",
    version,
    about = "Learn a writing voice from a corpus, then score new writing against it.",
    disable_help_subcommand = true
)]
struct Cli {
    /// Ingest files or directories into a profile
    #[arg(short = 'i', long, num_args = 1.., value_name = "PATH")]
    ingest: Vec<PathBuf>,

    /// Stage ingest/replace/remove as a recoverable batch; rebuild once
    #[arg(long, conflicts_with_all = ["ingest", "forget", "rebuild"])]
    batch: Option<PathBuf>,

    /// Set a profile's default register; 'whole' or 'auto' are also accepted
    #[arg(long)]
    default_register: Option<String>,

    /// Explicitly choose the nearest register (overrides the profile default)
    #[arg(long, conflicts_with = "tag")]
    auto_register: bool,

    /// Evaluate every held-out book group against the profiles in --against (JSON)
    #[arg(long, requires = "against", conflicts_with_all = ["auto_register", "analyze", "compare"])]
    evaluate_groups: bool,

    /// Score a file against a profile
    #[arg(short = 'a', long, value_name = "PATH")]
    analyze: Option<PathBuf>,

    /// Profile to use
    #[arg(
        short = 'p',
        long,
        value_name = "NAME",
        env = "VOICE_PROFILE",
        default_value = "default"
    )]
    profile: String,

    /// List profiles
    #[arg(long)]
    list: bool,

    /// Detailed profile statistics
    #[arg(long)]
    stats: bool,

    /// Create an empty profile
    #[arg(long, value_name = "NAME")]
    create: Option<String>,

    /// Delete a profile and its archive
    #[arg(long, value_name = "NAME", requires = "yes")]
    delete: Option<String>,

    /// Remove one archived document (sha prefix or source path)
    #[arg(long, value_name = "PATH|SHA")]
    forget: Option<String>,

    /// Recompute all vectors from the archive
    #[arg(long)]
    rebuild: bool,

    /// List archived documents
    #[arg(long = "ls-corpus")]
    ls_corpus: bool,

    /// Register tags for ingested documents
    #[arg(long, value_name = "TAG", value_delimiter = ',')]
    tag: Vec<String>,

    /// Human label for an ingested document
    #[arg(long, value_name = "TEXT")]
    title: Option<String>,

    /// Authored date (default: file mtime)
    #[arg(long, value_name = "YYYY-MM-DD")]
    date: Option<String>,

    /// Walk directories
    #[arg(long)]
    recursive: bool,

    /// Skip paths containing this substring (may repeat; '*' allowed)
    #[arg(long, value_name = "GLOB")]
    exclude: Vec<String>,

    /// Keep quoted replies and block quotes (default: strip them)
    #[arg(long = "no-strip-quotes")]
    no_strip_quotes: bool,

    /// Keep code blocks in the analyzed text
    #[arg(long)]
    keep_code: bool,

    /// Show what would happen, write nothing
    #[arg(long = "dry-run")]
    dry_run: bool,

    /// Restrict the profile to documents on or after this date
    #[arg(long, value_name = "YYYY-MM-DD")]
    since: Option<String>,

    /// Restrict the profile to documents on or before this date
    #[arg(long, value_name = "YYYY-MM-DD")]
    until: Option<String>,

    /// Machine-readable output
    #[arg(long)]
    json: bool,

    /// Suppress progress output
    #[arg(long)]
    quiet: bool,

    /// Confirm a destructive action
    #[arg(long)]
    yes: bool,

    /// Override the storage root
    #[arg(long = "data-dir", value_name = "DIR")]
    data_dir: Option<PathBuf>,

    /// Build the reference corpus from a directory of prose (§7.4)
    #[arg(long = "build-background", value_name = "DIR")]
    build_background: Option<PathBuf>,

    /// Add more documents to the existing reference corpus
    #[arg(long = "add-background", value_name = "DIR")]
    add_background: Option<PathBuf>,

    /// Reference corpus size, spread, and adequacy
    #[arg(long = "background-stats")]
    background_stats: bool,

    /// Number of ranked deviations to report
    #[arg(long, value_name = "N", default_value_t = 12)]
    top: usize,

    /// Exit 0 if the score reaches N, else exit 2. Defaults to the profile's own
    /// recommended threshold (D10)
    #[arg(long, value_name = "N")]
    threshold: Option<u8>,

    /// Window size in words for per-passage scoring
    #[arg(long, value_name = "N", default_value_t = score::DEFAULT_CHUNK_WORDS)]
    chunk: usize,

    /// Seed for impostor sampling; pin for reproducibility
    #[arg(long, value_name = "N", default_value_t = voice_analyzer_core::calibrate::DEFAULT_SEED)]
    seed: u64,

    /// Rescore with a fresh seed and a different impostor draw, and report the
    /// gap. Run this before trusting any draft (D9)
    #[arg(long)]
    verify: bool,

    /// Report every deviation, not just the top N
    #[arg(long)]
    full: bool,

    /// Verify this build end to end: tag, ingest, calibrate, score, and check
    /// that the numbers behave
    #[arg(long = "self-test")]
    self_test: bool,

    /// Remove the installed binary and skill (leaves your archive alone)
    #[arg(long)]
    uninstall: bool,

    /// Export a profile to a bundle
    #[arg(long, value_name = "FILE.vaprof")]
    export: Option<PathBuf>,

    /// Include the archived documents in the export
    #[arg(long = "with-corpus")]
    with_corpus: bool,

    /// Import a profile bundle into --profile
    #[arg(long, value_name = "FILE.vaprof")]
    import: Option<PathBuf>,

    /// Also score against these profiles — if the text matches them nearly as
    /// well, it is generic rather than characteristic (§8.7)
    #[arg(long, value_name = "NAME", value_delimiter = ',')]
    against: Vec<String>,

    /// Score two candidates head to head against the profile
    #[arg(long, num_args = 2, value_names = ["A", "B"])]
    compare: Vec<PathBuf>,

    /// Deep dive on one feature or family
    #[arg(long, value_name = "FEATURE|FAMILY")]
    explain: Option<String>,
}

/// Reads a candidate, treating "-" as stdin.
fn read_candidate(path: &std::path::Path) -> Result<String, Error> {
    if path.as_os_str() == "-" {
        use std::io::Read;
        let mut s = String::new();
        std::io::stdin()
            .read_to_string(&mut s)
            .map_err(|e| Error::Io(e, PathBuf::from("<stdin>")))?;
        return Ok(s);
    }
    voice_analyzer_core::error::io(std::fs::read_to_string(path), path)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(&cli) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(match e {
                Error::SchemaMismatch { .. } => EXIT_SCHEMA,
                Error::BelowScoringFloor { .. } => EXIT_BELOW_FLOOR,
                _ => EXIT_USAGE,
            })
        }
    }
}

fn filter(cli: &Cli) -> Filter {
    Filter {
        since: cli.since.clone(),
        until: cli.until.clone(),
        tag: None,
        include_short: false,
    }
}

fn run(cli: &Cli) -> Result<u8, Error> {
    for d in [&cli.date, &cli.since, &cli.until].into_iter().flatten() {
        if !voice_analyzer_core::date::is_valid(d) {
            return Err(Error::Unsupported(format!(
                "'{d}' is not a date; expected YYYY-MM-DD"
            )));
        }
    }

    if cli.self_test {
        let report = voice_analyzer_core::selftest::run();
        for c in &report.checks {
            println!(
                "  {} {:<44} {}",
                if c.ok { "PASS" } else { "FAIL" },
                c.name,
                c.detail
            );
        }
        return Ok(if report.passed() {
            println!("\nself-test passed ({} checks)", report.checks.len());
            EXIT_OK
        } else {
            eprintln!(
                "\nself-test FAILED: {} of {} checks",
                report.failures(),
                report.checks.len()
            );
            EXIT_USAGE
        });
    }

    if cli.uninstall {
        return uninstall(cli);
    }

    if cli.dry_run && cli.ingest.is_empty() && cli.batch.is_none() {
        return Err(Error::Unsupported(
            "--dry-run requires --ingest or --batch".into(),
        ));
    }
    let st = store::Store::open(cli.data_dir.clone())?;

    if let Some(name) = &cli.create {
        let _writer = voice_analyzer_core::batch::Lock::acquire(&st, name)?;
        st.create_profile(name)?;
        println!(
            "created profile '{name}' at {}",
            st.profile_dir(name).display()
        );
        return Ok(EXIT_OK);
    }

    if let Some(name) = &cli.delete {
        let _writer = voice_analyzer_core::batch::Lock::acquire(&st, name)?;
        let ps = st.open_profile(name)?;
        let (docs, words) = ps.manifest.totals()?;
        drop(ps);
        st.delete_profile(name)?;
        println!("deleted profile '{name}' ({docs} documents, {words} words)");
        return Ok(EXIT_OK);
    }

    if cli.list {
        return report::list(&st, cli.json);
    }

    if cli.background_stats {
        return report::background_stats(&st, cli.json);
    }

    if let Some(dir) = cli
        .build_background
        .as_ref()
        .or(cli.add_background.as_ref())
    {
        let adding = cli.add_background.is_some();
        let tagger = tagger::embedded();
        let texts = background::read_dir_texts(dir)?;
        if texts.is_empty() {
            return Err(Error::Unsupported(format!(
                "no .txt or .md files under {}",
                dir.display()
            )));
        }
        let n_new = texts.len();
        let built = background::vectors_from_texts(texts, &tagger);
        let (mut vectors, mut words, skipped) = (built.vectors, built.words, built.skipped);

        if adding {
            if let Ok(existing) = background::Background::load(st.root()) {
                if !existing.is_bootstrap {
                    let mut merged = existing.impostors;
                    for i in 0..vectors.rows() {
                        if let Some(r) = vectors.row(i) {
                            let r = r.to_vec();
                            merged.push(&r);
                        }
                    }
                    words += existing.stats.words;
                    vectors = merged;
                }
            }
        }

        let mut stats = background::build(
            &dir.display().to_string(),
            0, // Directory inputs carry no verified author identities.
            words,
            &vectors,
        );
        let mut common: Vec<(String, u32)> = built
            .phrases
            .iter()
            .filter(|(p, c)| **c >= 20 && p.split(' ').count() <= 2)
            .map(|(p, c)| (p.clone(), *c))
            .collect();
        common.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        common.truncate(1500);
        stats.common = common;
        let table = voice_analyzer_core::phrases::PhraseTable::build(
            &built.phrases,
            built.phrase_total,
            built.docs,
            3,
            60_000,
        );
        background::save(st.root(), &stats, &vectors, &table)?;
        println!(
            "{} background from {} files ({} skipped below the length floor)",
            if adding { "extended" } else { "built" },
            n_new,
            skipped
        );
        return report::background_stats(&st, cli.json);
    }

    // Import runs before the profile is opened: the whole point is that the
    // profile does not exist yet.
    if let Some(src) = &cli.import {
        let _writer = voice_analyzer_core::batch::Lock::acquire(&st, &cli.profile)?;
        let n = voice_analyzer_core::bundle::import(&st, &cli.profile, src, cli.yes)?;
        println!("imported {} files into profile '{}'", n, cli.profile);
        println!("  run --rebuild if the bundle came from a different build");
        return Ok(EXIT_OK);
    }

    if let Some(path) = &cli.batch {
        let result = voice_analyzer_core::batch::run(
            &st,
            &cli.profile,
            path,
            cli.dry_run,
            cli.seed,
            cli.quiet,
        )?;
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(EXIT_OK);
    }

    let _writer = if !cli.dry_run
        && (!cli.ingest.is_empty()
            || cli.forget.is_some()
            || cli.rebuild
            || cli.default_register.is_some())
    {
        Some(voice_analyzer_core::batch::Lock::acquire(
            &st,
            &cli.profile,
        )?)
    } else {
        None
    };
    // Everything below operates on a specific profile.
    let ps = match st.open_profile(&cli.profile) {
        Ok(p) => p,
        Err(Error::NoSuchProfile(n)) if !cli.ingest.is_empty() && !cli.dry_run => {
            // Ingesting into a profile that does not exist yet is the common
            // first command; making the user run --create first would be
            // ceremony for its own sake. --dry-run is exempt: it promises to
            // write nothing, and creating a directory is writing something.
            if !cli.quiet {
                eprintln!("creating profile '{n}'");
            }
            st.create_profile(&n)?
        }
        Err(e) => return Err(e),
    };

    if let Some(tag) = &cli.default_register {
        if tag != "whole" && tag != "auto" {
            let p = profile::load(&ps)?
                .ok_or_else(|| Error::Unsupported("ingest documents first".into()))?;
            if p.register(tag).is_none() {
                return Err(Error::Unsupported(format!("register '{tag}' is not ready")));
            }
        }
        ps.manifest.set_meta("default_register", tag)?;
        println!("default register: {tag}");
        return Ok(EXIT_OK);
    }

    if cli.evaluate_groups {
        let mut names = vec![cli.profile.clone()];
        names.extend(cli.against.iter().cloned());
        let register = cli
            .tag
            .first()
            .cloned()
            .or(ps.manifest.meta("default_register")?)
            .unwrap_or_else(|| "whole".into());
        let result = voice_analyzer_core::evaluate::groups(&st, &names, &register)?;
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(EXIT_OK);
    }

    if let Some(dest) = &cli.export {
        let (n, bytes) = voice_analyzer_core::bundle::export(&ps, dest, cli.with_corpus)?;
        println!(
            "exported {} files ({:.1} MB) to {}",
            n,
            bytes as f64 / 1e6,
            dest.display()
        );
        if cli.with_corpus {
            println!(
                "  this bundle contains the archived writing itself — treat it as personal data"
            );
        }
        return Ok(EXIT_OK);
    }

    if let Some(needle) = &cli.forget {
        let sha = ingest::forget(&ps, needle)?;
        let bg = background::Background::load(st.root())?;
        let tagger = tagger::embedded();
        profile::rebuild_full(&ps, &filter(cli), &bg, &tagger)?;
        calibrate::recalibrate(&ps, &filter(cli), &bg, cli.seed)?;
        println!(
            "forgot {} and rebuilt the profile",
            &sha[..16.min(sha.len())]
        );
        return Ok(EXIT_OK);
    }

    if cli.rebuild {
        let tagger = tagger::embedded();
        let n = ingest::rebuild_vectors(&ps, &tagger)?;
        let bg = background::Background::load(st.root())?;
        let p = profile::rebuild_full(&ps, &filter(cli), &bg, &tagger)?;
        let cal = calibrate::recalibrate(&ps, &filter(cli), &bg, cli.seed)?;
        println!(
            "rebuilt {n} vectors under feature schema {:x} ({} documents, {} words)",
            p.schema_version, p.doc_count, p.word_count
        );
        println!(
            "recalibrated: {} genuine / {} impostor points, AUC {:.3} ({})",
            cal.main.n_genuine,
            cal.main.n_impostor,
            cal.main.auc,
            cal.main.quality()
        );
        for (tag, c) in &cal.registers {
            println!(
                "  register '{tag}': {} genuine points, AUC {:.3} ({})",
                c.n_genuine,
                c.auc,
                c.quality()
            );
        }
        return Ok(EXIT_OK);
    }

    if cli.ls_corpus {
        return report::ls_corpus(&ps, &filter(cli), cli.json);
    }

    if !cli.ingest.is_empty() {
        let opts = ingest::IngestOptions {
            tags: cli.tag.clone(),
            title: cli.title.clone(),
            date: cli.date.clone(),
            recursive: cli.recursive,
            exclude: cli.exclude.clone(),
            dry_run: cli.dry_run,
            normalize: normalize::Options {
                strip_quotes: !cli.no_strip_quotes,
                keep_code: cli.keep_code,
            },
        };
        let tagger = tagger::embedded();
        let r = ingest::ingest(&ps, &tagger, &cli.ingest, &opts)?;
        let (p, cal) = if cli.dry_run {
            (profile::load(&ps)?, None)
        } else if r.added.is_empty() && r.too_short.is_empty() {
            // Content-addressed re-ingestion must also be a computational no-op.
            (
                profile::load(&ps)?,
                calibrate::load_fresh(&ps, &background::Background::load(st.root())?)?
                    .map(|s| s.main),
            )
        } else {
            if !cli.quiet {
                eprintln!("rebuilding profile and calibrating...");
            }
            // §13.4: calibration is cheap enough to always be fresh, so the
            // score is never judged against a profile that no longer exists.
            let bg = background::Background::load(st.root())?;
            let p = profile::rebuild_full(&ps, &filter(cli), &bg, &tagger)?;
            let cal = calibrate::recalibrate(&ps, &filter(cli), &bg, cli.seed)?;
            (Some(p), Some(cal.main))
        };
        return report::ingest(&r, p.as_ref(), cal.as_ref(), cli.dry_run, cli.json);
    }

    if !cli.compare.is_empty() {
        let p = profile::load(&ps)?.ok_or_else(|| {
            Error::Unsupported(format!("profile '{}' has nothing ingested yet", ps.name))
        })?;
        let bg = background::Background::load(st.root())?;
        let tagger = tagger::embedded();
        let calset = calibrate::load_fresh(&ps, &bg)?;
        let opts = normalize::Options {
            strip_quotes: !cli.no_strip_quotes,
            keep_code: cli.keep_code,
        };
        let vindex = voice_analyzer_core::verbatim::Index::load(&ps.dir.join("verbatim.bin"));
        let guards = score::Guards {
            verbatim: &vindex,
            idiolect: &p.idiolect,
            self_overlap_p95: p.verbatim_self_overlap_p95,
        };
        let mut scored = Vec::new();
        for path in &cli.compare {
            let text = read_candidate(path)?;
            let (chosen, selection) = choose_register(cli, &ps, &p, &text, &opts, &tagger)?;
            let stats = chosen
                .as_deref()
                .and_then(|t| p.register(t))
                .map(|r| r.stats())
                .unwrap_or_else(|| p.stats());
            let cal = calset.as_ref().and_then(|cs| {
                let (c, own) = cs.for_register(chosen.as_deref());
                (chosen.is_none() || own).then_some(c)
            });
            let mut r = score::score_document(
                &text,
                &opts,
                &stats,
                &bg,
                cal,
                &tagger,
                cli.top,
                cli.chunk,
                cli.threshold,
                cli.seed,
                Some(&guards),
            );
            r.register_used = chosen;
            r.register_selection = Some(selection);
            r.register_calibrated = calset
                .as_ref()
                .is_some_and(|cs| cs.for_register(r.register_used.as_deref()).1);
            scored.push((path.clone(), r));
        }
        return report::compare(&p, &scored, cli.json);
    }

    if let Some(what) = &cli.explain {
        let p = profile::load(&ps)?.ok_or_else(|| {
            Error::Unsupported(format!("profile '{}' has nothing ingested yet", ps.name))
        })?;
        let candidate = match &cli.analyze {
            Some(path) => {
                let text = read_candidate(path)?;
                let bg = background::Background::load(st.root())?;
                let tagger = tagger::embedded();
                let opts = normalize::Options {
                    strip_quotes: !cli.no_strip_quotes,
                    keep_code: cli.keep_code,
                };
                let d = voice_analyzer_core::doc::Doc::from_raw(&text, &opts, &tagger);
                Some((
                    voice_analyzer_core::features::extract(&d, &tagger),
                    bg,
                    d.word_count,
                ))
            }
            None => None,
        };
        return report::explain(&p, what, candidate.as_ref(), cli.json);
    }

    if cli.stats {
        let bg = background::Background::load(st.root())?;
        let cs = calibrate::load_fresh(&ps, &bg)?;
        return report::stats(&ps, &filter(cli), cs.as_ref().map(|c| &c.main), cli.json);
    }

    if let Some(path) = &cli.analyze {
        let p = profile::load(&ps)?.ok_or_else(|| {
            Error::Unsupported(format!("profile '{}' has nothing ingested yet", ps.name))
        })?;
        let current = voice_analyzer_core::features::schema_version();
        if p.schema_version != current {
            return Err(Error::SchemaMismatch {
                stored: p.schema_version,
                current,
            });
        }
        let text = if path.as_os_str() == "-" {
            use std::io::Read;
            let mut s = String::new();
            std::io::stdin()
                .read_to_string(&mut s)
                .map_err(|e| Error::Io(e, PathBuf::from("<stdin>")))?;
            s
        } else {
            voice_analyzer_core::error::io(std::fs::read_to_string(path), path)?
        };
        let bg = background::Background::load(st.root())?;
        let tagger = tagger::embedded();
        let opts = normalize::Options {
            strip_quotes: !cli.no_strip_quotes,
            keep_code: cli.keep_code,
        };
        let calset = calibrate::load_fresh(&ps, &bg)?;

        let (chosen, selection) = choose_register(cli, &ps, &p, &text, &opts, &tagger)?;
        let stats = match chosen.as_deref().and_then(|t| p.register(t)) {
            Some(r) => r.stats(),
            None => p.stats(),
        };
        let (cal_ref, own_cal) = match &calset {
            Some(cs) => {
                let (c, own) = cs.for_register(chosen.as_deref());
                ((chosen.is_none() || own).then_some(c), own)
            }
            None => (None, false),
        };
        // D9: the agent loop gets full disclosure. Withholding deviations buys a
        // speed bump against an adversary that is working on the user's behalf,
        // at the cost of every honest iteration.
        let top = if cli.full || cli.json {
            usize::MAX
        } else {
            cli.top
        };
        let vindex = voice_analyzer_core::verbatim::Index::load(&ps.dir.join("verbatim.bin"));
        let guards = score::Guards {
            verbatim: &vindex,
            idiolect: &p.idiolect,
            self_overlap_p95: p.verbatim_self_overlap_p95,
        };
        let g = Some(&guards);
        let mut scored = if cli.verify {
            score::score_and_verify(
                &text,
                &opts,
                &stats,
                &bg,
                cal_ref,
                &tagger,
                top,
                cli.chunk,
                cli.threshold,
                cli.seed,
                g,
            )
        } else {
            score::score_document(
                &text,
                &opts,
                &stats,
                &bg,
                cal_ref,
                &tagger,
                top,
                cli.chunk,
                cli.threshold,
                cli.seed,
                g,
            )
        };
        scored.register_selection = Some(selection);
        scored.register_used = chosen.clone();
        scored.register_calibrated = own_cal;
        let cal = cal_ref.cloned();
        // §8.7: a text that matches this profile and several others equally
        // well is not a match, it is unremarkable prose.
        let mut rivals: Vec<(String, Option<u8>)> = Vec::new();
        for other in &cli.against {
            if other == &cli.profile {
                continue;
            }
            let ops = st.open_profile(other)?;
            let Some(op) = profile::load(&ops)? else {
                continue;
            };
            let ocal = calibrate::load_fresh(&ops, &bg)?;
            let (oc, _) = match &ocal {
                Some(cs) => {
                    let (c, own) = cs.for_register(chosen.as_deref());
                    ((chosen.is_none() || own).then_some(c), own)
                }
                None => (None, false),
            };
            let other_stats = match chosen.as_deref() {
                Some(t) => match op.register(t) {
                    Some(r) => r.stats(),
                    None => {
                        rivals.push((other.clone(), None));
                        continue;
                    }
                },
                None => op.stats(),
            };
            let r = score::score_document(
                &text,
                &opts,
                &other_stats,
                &bg,
                oc,
                &tagger,
                0,
                cli.chunk,
                None,
                cli.seed,
                None,
            );
            rivals.push((other.clone(), r.style_score));
        }

        let code = report::analyze(path, &p, &bg, cal.as_ref(), &scored, &rivals, cli.json)?;
        if code != EXIT_OK {
            return Ok(code);
        }
        return Ok(match scored.passed {
            Some(false) => EXIT_THRESHOLD,
            _ => EXIT_OK,
        });
    }

    // No action given.
    eprintln!("nothing to do. Try --help, --list, or -i <path> -p <profile>.");
    Ok(EXIT_USAGE)
}

/// Removes the installed footprint. Deliberately leaves `~/.voice_analyzer/`
/// alone: that directory holds an archive of personal writing and a background
/// corpus, both expensive to rebuild and neither reproducible from anywhere else.
fn uninstall(cli: &Cli) -> Result<u8, Error> {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let bin = PathBuf::from(&home).join(".local/bin/voice_analyzer");
    let skill = PathBuf::from(&home).join(".claude/skills/voice-analyzer");
    let mut removed = Vec::new();

    if bin.exists() || std::fs::symlink_metadata(&bin).is_ok() {
        std::fs::remove_file(&bin).map_err(|e| Error::Io(e, bin.clone()))?;
        removed.push(bin.display().to_string());
    }
    if skill.exists() {
        std::fs::remove_dir_all(&skill).map_err(|e| Error::Io(e, skill.clone()))?;
        removed.push(skill.display().to_string());
    }

    if removed.is_empty() {
        println!("nothing installed to remove");
    } else {
        for r in &removed {
            println!("removed {r}");
        }
    }
    let data = cli
        .data_dir
        .clone()
        .unwrap_or_else(voice_analyzer_core::store::default_root);
    println!(
        "\nleft alone: {}\n  your archived writing and background corpus. Delete it yourself \
         if you really mean to — it cannot be rebuilt from anywhere else.",
        data.display()
    );
    Ok(EXIT_OK)
}

/// Kept so the feature registry is reachable from the binary for --version-style
/// diagnostics; also proves the two crates agree on the schema.
pub fn schema() -> u64 {
    features::schema_version()
}

fn choose_register(
    cli: &Cli,
    ps: &store::ProfileStore,
    p: &profile::Profile,
    text: &str,
    opts: &normalize::Options,
    tagger: &tagger::Tagger<'_>,
) -> Result<(Option<String>, String), Error> {
    let default = ps
        .manifest
        .meta("default_register")?
        .unwrap_or_else(|| "whole".into());
    let requested = cli
        .tag
        .first()
        .map(String::as_str)
        .unwrap_or(if cli.auto_register { "auto" } else { &default });
    let chosen = match requested {
        "whole" => None,
        "auto" => p
            .nearest_register(&features::extract(
                &voice_analyzer_core::doc::Doc::from_raw(text, opts, tagger),
                tagger,
            ))
            .map(|r| r.tag.clone()),
        t => {
            if p.register(t).is_none() {
                return Err(Error::Unsupported(format!(
                    "register '{t}' is missing or too small; choose a ready register or 'whole'"
                )));
            }
            Some(t.to_string())
        }
    };
    let selection = format!(
        "{}: {}",
        if !cli.tag.is_empty() {
            "explicit"
        } else if cli.auto_register {
            "explicit auto"
        } else {
            "profile default"
        },
        if requested == "auto" {
            "nearest centroid using standardized scalar features"
        } else {
            requested
        }
    );
    Ok((chosen, selection))
}
