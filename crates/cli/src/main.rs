//! voice_analyzer CLI (§3).
//!
//! This binary owns exit codes, printing, and argument parsing; all logic lives
//! in `voice_analyzer_core` (§13.8).

use clap::Parser;
use std::path::PathBuf;
use std::process::ExitCode;
use voice_analyzer_core::error::Error;
use voice_analyzer_core::store::manifest::{DocRecord, Filter};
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

    /// Score a file (or '-') against a profile. Exits 0 only if it reaches the
    /// pass mark, 2 if it does not, 3 if no score is possible
    #[arg(short = 'a', long, value_name = "PATH", conflicts_with_all = [
        "ingest", "batch", "forget", "rebuild", "create", "delete", "list", "stats", "ls_corpus",
        "default_register", "export", "import", "compare", "exemplars", "build_background",
        "add_background", "background_stats", "self_test", "uninstall",
    ])]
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

    /// Recompute all vectors from the archive. --since/--until set the profile's
    /// date window, which then lasts until the next --rebuild that changes it
    #[arg(long)]
    rebuild: bool,

    /// With --rebuild: rebuild every profile
    #[arg(long, requires = "rebuild", conflicts_with_all = ["since", "until", "all_dates"])]
    all: bool,

    /// With --rebuild: drop the profile's date window
    #[arg(long, requires = "rebuild", conflicts_with_all = ["since", "until"])]
    all_dates: bool,

    /// List archived documents
    #[arg(long = "ls-corpus")]
    ls_corpus: bool,

    /// Register tags: given to ingested documents, or the register to compare with or list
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

    /// With --rebuild or --ls-corpus: only documents on or after this date
    #[arg(long, value_name = "YYYY-MM-DD")]
    since: Option<String>,

    /// With --rebuild or --ls-corpus: only documents on or before this date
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

    /// Rescore with 5 fresh seeds and impostor draws, and report whether the draft
    /// stays on the same side of the pass mark. Run this before trusting any draft (D9)
    #[arg(long)]
    verify: bool,

    /// Report every deviation, not just the top N. With --stats --json: include
    /// the wide comparison columns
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

    /// With -a or --compare: the draft is a new version of this archived document
    /// (sha prefix or source path), so sharing its sentences is not copying. May
    /// repeat
    #[arg(long, value_name = "SHA|PATH", conflicts_with = "explain")]
    revises: Vec<String>,

    /// Deep dive on one feature or family
    #[arg(long, value_name = "FEATURE|FAMILY")]
    explain: Option<String>,

    /// Print the author's own passages closest in subject to this file (or '-'),
    /// to read before drafting
    #[arg(long, value_name = "PATH")]
    exemplars: Option<PathBuf>,

    /// Number of exemplars
    #[arg(long, value_name = "N", default_value = "3", requires = "exemplars",
          value_parser = clap::value_parser!(u8).range(1..))]
    n: u8,
}

/// Reads a candidate in any format `--ingest` accepts. Standard input ("-") and
/// files with an unknown extension or none are plain text.
fn read_candidate(path: &std::path::Path) -> Result<String, Error> {
    use voice_analyzer_core::extract;
    if path.as_os_str() == "-" {
        use std::io::Read;
        let mut s = String::new();
        std::io::stdin()
            .read_to_string(&mut s)
            .map_err(|e| Error::Io(e, PathBuf::from("<stdin>")))?;
        return Ok(s);
    }
    let bytes = voice_analyzer_core::error::io(std::fs::read(path), path)?;
    // Word processor files this build cannot read get `text_of`'s advice, not
    // a score of their markup.
    let binary = matches!(
        extract::ext(path).as_deref(),
        Some("doc" | "rtf" | "docx" | "pdf")
    );
    if binary || extract::is_supported(path) {
        return extract::text_of(path, &bytes);
    }
    String::from_utf8(bytes)
        .map_err(|_| Error::Unsupported(format!("{} is not valid UTF-8", path.display())))
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) => {
            let _ = e.print();
            // clap would exit 2, which here means "below the pass mark".
            return ExitCode::from(if e.use_stderr() { EXIT_USAGE } else { EXIT_OK });
        }
    };
    match run(&cli) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(match e {
                Error::SchemaMismatch { .. } | Error::Stale(_) => EXIT_SCHEMA,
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

/// "since 2020-01-01, until 2022-12-31", or None for an unlimited window.
fn describe_window(f: &Filter) -> Option<String> {
    let parts: Vec<String> = [("since", &f.since), ("until", &f.until)]
        .into_iter()
        .filter_map(|(k, d)| d.as_ref().map(|d| format!("{k} {d}")))
        .collect();
    (!parts.is_empty()).then(|| parts.join(", "))
}

/// Recomputes one profile from its archive, and reports it under `label`.
fn rebuild(
    cli: &Cli,
    st: &store::Store,
    ps: &store::ProfileStore,
    label: &str,
) -> Result<(), Error> {
    let changes_window = cli.all_dates || cli.since.is_some() || cli.until.is_some();
    let window = if changes_window {
        filter(cli)
    } else {
        ingest::stored_window(ps)?
    };
    let tagger = tagger::embedded();
    let n = ingest::rebuild_vectors(ps, &tagger)?;
    ingest::set_window(ps, &window)?;
    let bg = background::Background::load(st.root())?;
    let p = profile::rebuild_full(ps, &window, &bg, &tagger)?;
    let cal = calibrate::recalibrate(ps, &window, &bg, cli.seed)?;
    println!(
        "{label}rebuilt {n} vectors under feature schema {:x} ({} documents, {} words)",
        p.schema_version, p.doc_count, p.word_count
    );
    if let Some(w) = describe_window(&window) {
        println!(
            "  date window {}: {w} (--rebuild --all-dates removes it)",
            if changes_window { "set" } else { "kept" }
        );
    }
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
    Ok(())
}

fn rebuild_all(cli: &Cli, st: &store::Store) -> Result<u8, Error> {
    let names = st.list_profiles()?;
    let mut failed = 0;
    for name in &names {
        let done = voice_analyzer_core::batch::Lock::acquire(st, name)
            .and_then(|writer| {
                rebuild(cli, st, &st.open_profile(name)?, &format!("{name}: "))?;
                writer.repaired()
            });
        if let Err(e) = done {
            eprintln!("{name}: {e}");
            failed += 1;
        }
    }
    println!("{} of {} profiles rebuilt", names.len() - failed, names.len());
    Ok(if failed == 0 { EXIT_OK } else { EXIT_USAGE })
}

fn load_profile(ps: &store::ProfileStore) -> Result<profile::Profile, Error> {
    profile::load(ps)?.ok_or_else(|| {
        Error::Unsupported(format!("profile '{}' has nothing ingested yet", ps.name))
    })
}

fn check_schema(p: &profile::Profile) -> Result<(), Error> {
    let current = features::schema_version();
    if p.schema_version != current {
        return Err(Error::SchemaMismatch {
            stored: p.schema_version,
            current,
        });
    }
    Ok(())
}

fn run(cli: &Cli) -> Result<u8, Error> {
    for d in [&cli.date, &cli.since, &cli.until].into_iter().flatten() {
        if !voice_analyzer_core::date::is_valid(d) {
            return Err(Error::Unsupported(format!(
                "'{d}' is not a date; expected YYYY-MM-DD"
            )));
        }
    }

    if (cli.since.is_some() || cli.until.is_some()) && !cli.rebuild && !cli.ls_corpus {
        return Err(Error::Unsupported(
            "--since/--until here would be ignored; a profile's date window is set with \
             --rebuild --since/--until and then kept"
                .into(),
        ));
    }

    if !cli.revises.is_empty() && cli.analyze.is_none() && cli.compare.is_empty() {
        return Err(Error::Unsupported("--revises goes with -a or --compare".into()));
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
        let writer = voice_analyzer_core::batch::Lock::acquire(&st, name)?;
        let ps = st.open_profile(name)?;
        let (docs, words) = ps.manifest.totals()?;
        drop(ps);
        st.delete_profile(name)?;
        writer.repaired()?;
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
        let texts = background::read_dir_texts(dir)?;
        if texts.is_empty() {
            return Err(Error::Unsupported(format!(
                "no readable documents under {}",
                dir.display()
            )));
        }
        // The shipped background is never added to: it is replaced.
        let old = match cli.add_background {
            Some(_) => Some(background::Background::load(st.root())?).filter(|b| !b.is_bootstrap),
            None => None,
        };
        if old.as_ref().is_some_and(|b| b.windows.meta.is_empty()) {
            return Err(Error::Stale(
                "your background was built before passages were kept and cannot be added to; run \
                 --build-background on all of its files"
                    .into(),
            ));
        }
        let mut source = dir.display().to_string();
        if let Some(old) = &old {
            source = format!("{} + {source}", old.stats.source);
        }
        let (bg, skipped) =
            background::from_texts(&source, &texts, old.as_ref(), &tagger::embedded());
        if skipped == texts.len() {
            return Err(Error::Unsupported(format!(
                "every document under {} is shorter than {} words",
                dir.display(),
                ingest::MIN_WORDS
            )));
        }
        background::save(st.root(), &bg)?;
        if !cli.json {
            println!(
                "{} background from {} files ({skipped} skipped below the length floor)\n\
                 run --rebuild --all now: profiles are calibrated against the background\n",
                if old.is_some() { "extended" } else { "built" },
                texts.len(),
            );
        }
        return report::background_stats(&st, cli.json);
    }

    // Import runs before the profile is opened: the whole point is that the
    // profile does not exist yet.
    if let Some(src) = &cli.import {
        let writer = voice_analyzer_core::batch::Lock::acquire(&st, &cli.profile)?;
        let n = voice_analyzer_core::bundle::import(&st, &cli.profile, src, cli.yes)?;
        writer.repaired()?;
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

    if cli.all {
        return rebuild_all(cli, &st);
    }

    let writer = if !cli.dry_run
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

    if let Some(writer) = writer.as_ref().filter(|w| w.needs_repair() && !cli.rebuild) {
        let window = ingest::stored_window(&ps)?;
        let bg = background::Background::load(st.root())?;
        let tagger = tagger::embedded();
        ingest::rebuild_vectors(&ps, &tagger)?;
        profile::rebuild_full(&ps, &window, &bg, &tagger)?;
        calibrate::recalibrate(&ps, &window, &bg, cli.seed)?;
        writer.repaired()?;
        eprintln!("rebuilt '{}' from its archive first", ps.name);
    }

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
        let window = ingest::stored_window(&ps)?;
        let sha = ingest::forget(&ps, needle)?;
        let bg = background::Background::load(st.root())?;
        let tagger = tagger::embedded();
        profile::rebuild_full(&ps, &window, &bg, &tagger)?;
        calibrate::recalibrate(&ps, &window, &bg, cli.seed)?;
        println!(
            "forgot {} and rebuilt the profile",
            &sha[..16.min(sha.len())]
        );
        return Ok(EXIT_OK);
    }

    if cli.rebuild {
        rebuild(cli, &st, &ps, "")?;
        if let Some(writer) = &writer {
            writer.repaired()?;
        }
        return Ok(EXIT_OK);
    }

    if cli.ls_corpus {
        return report::ls_corpus(&ps, &filter(cli), &cli.tag, cli.json);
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
        let window = ingest::stored_window(&ps)?;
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
            let p = profile::rebuild_full(&ps, &window, &bg, &tagger)?;
            let cal = calibrate::recalibrate(&ps, &window, &bg, cli.seed)?;
            if let Some(w) = describe_window(&window) {
                eprintln!(
                    "this profile only covers documents {w}; others are archived but not used \
                     (--rebuild --all-dates removes the limit)"
                );
            }
            (Some(p), Some(cal.main))
        };
        return report::ingest(&r, p.as_ref(), cal.as_ref(), cli.dry_run, cli.json);
    }

    if !cli.compare.is_empty() {
        let p = load_profile(&ps)?;
        let bg = background::Background::load(st.root())?;
        let tagger = tagger::embedded();
        let calset = calibrate::load_fresh(&ps, &bg)?;
        let opts = normalize::Options {
            strip_quotes: !cli.no_strip_quotes,
            keep_code: cli.keep_code,
        };
        let (vindex, revised) = copying_check(cli, &ps, &p, &tagger)?;
        let guards = score::Guards {
            verbatim: &vindex,
            idiolect: &p.idiolect,
            self_overlap_p95: p.verbatim_self_overlap_p95,
        };
        for d in &revised {
            eprintln!("revising {} '{}'", &d.sha[..10], d.title);
        }
        let mut scored = Vec::new();
        for path in &cli.compare {
            let text = read_candidate(path)?;
            let (chosen, selection) = choose_register(cli, &ps, &p, Some(&text), &opts, &tagger)?;
            let stats = chosen
                .as_deref()
                .and_then(|t| p.register(t))
                .map(|r| r.stats())
                .unwrap_or_else(|| p.stats());
            let cal = own_calibration(calset.as_ref(), chosen.as_deref());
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
        let p = load_profile(&ps)?;
        check_schema(&p)?;
        let tagger = tagger::embedded();
        let opts = normalize::Options {
            strip_quotes: !cli.no_strip_quotes,
            keep_code: cli.keep_code,
        };
        let text = cli.analyze.as_deref().map(read_candidate).transpose()?;
        let (register, _) = choose_register(cli, &ps, &p, text.as_deref(), &opts, &tagger)?;
        let candidate = match text {
            Some(text) => {
                let d = voice_analyzer_core::doc::Doc::from_raw(&text, &opts, &tagger);
                let calset =
                    calibrate::load_fresh(&ps, &background::Background::load(st.root())?)?;
                let whole = match register.as_deref().and_then(|t| p.register(t)) {
                    Some(r) => r.stats(),
                    None => p.stats(),
                };
                let cal = own_calibration(calset.as_ref(), register.as_deref());
                Some(report::Draft {
                    vector: features::extract(&d, &tagger),
                    words: d.word_count,
                    length_matched: cal.is_some_and(|c| !c.by_length.is_empty()),
                    author: cal.map_or(whole.clone(), |c| c.stats_at(d.word_count, &whole)),
                })
            }
            None => None,
        };
        return report::explain(
            &p,
            register.as_deref(),
            what,
            candidate.as_ref(),
            cli.json,
        );
    }

    if let Some(path) = &cli.exemplars {
        let p = load_profile(&ps)?;
        check_schema(&p)?;
        let text = read_candidate(path)?;
        let tagger = tagger::embedded();
        let opts = normalize::Options {
            strip_quotes: !cli.no_strip_quotes,
            keep_code: cli.keep_code,
        };
        let (register, _) = choose_register(cli, &ps, &p, Some(&text), &opts, &tagger)?;
        let stats = match register.as_deref().and_then(|t| p.register(t)) {
            Some(r) => r.stats(),
            None => p.stats(),
        };
        let among = Filter {
            since: p.since.clone(),
            until: p.until.clone(),
            tag: register.clone(),
            include_short: false,
        };
        let found = voice_analyzer_core::exemplars::find(
            &ps,
            &text,
            &opts,
            &stats,
            &among,
            cli.n.into(),
            &tagger,
        )?;
        return report::exemplars(&p, register.as_deref(), &found, cli.json);
    }

    if cli.stats {
        let Some(p) = profile::load(&ps)? else {
            println!("profile '{}' has nothing ingested yet", ps.name);
            return Ok(EXIT_OK);
        };
        check_schema(&p)?;
        let bg = background::Background::load(st.root())?;
        let cs = calibrate::load_fresh(&ps, &bg)?;
        let (register, _) = choose_register(
            cli,
            &ps,
            &p,
            None,
            &normalize::Options::default(),
            &tagger::embedded(),
        )?;
        let cal = cs.as_ref().and_then(|c| match &register {
            Some(t) => c.registers.get(t).filter(|c| c.usable),
            None => Some(&c.main),
        });
        return report::stats(&ps, &p, register.as_deref(), cal, cli.json, cli.full);
    }

    if let Some(path) = &cli.analyze {
        // An empty profile is the far end of "below the floor", not a usage error.
        let p = profile::load(&ps)?.ok_or(Error::BelowScoringFloor { docs: 0, words: 0 })?;
        check_schema(&p)?;
        let text = read_candidate(path)?;
        let bg = background::Background::load(st.root())?;
        let tagger = tagger::embedded();
        let opts = normalize::Options {
            strip_quotes: !cli.no_strip_quotes,
            keep_code: cli.keep_code,
        };
        let calset = calibrate::load_fresh(&ps, &bg)?;

        let (chosen, selection) = choose_register(cli, &ps, &p, Some(&text), &opts, &tagger)?;
        let stats = match chosen.as_deref().and_then(|t| p.register(t)) {
            Some(r) => r.stats(),
            None => p.stats(),
        };
        let cal_ref = own_calibration(calset.as_ref(), chosen.as_deref());
        // D9: the agent loop gets full disclosure. Withholding deviations buys a
        // speed bump against an adversary that is working on the user's behalf,
        // at the cost of every honest iteration.
        let top = if cli.full || cli.json {
            usize::MAX
        } else {
            cli.top
        };
        let (vindex, revised) = copying_check(cli, &ps, &p, &tagger)?;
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
        scored.register_calibrated = chosen.is_some() && cal_ref.is_some();
        if scored.distances.words == 0 {
            scored.score = None;
            scored.style_score = None;
            scored.copy_penalty = None;
            scored.passed = None;
        }
        let cal = cal_ref.cloned();
        let no_score = scored.score.is_none().then(|| {
            let register_cal = chosen
                .as_ref()
                .and_then(|t| calset.as_ref()?.registers.get(t));
            no_score_reason(&p, &scored, cal_ref.or(register_cal))
        });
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
            let oc = own_calibration(ocal.as_ref(), chosen.as_deref());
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

        report::analyze(
            path,
            &p,
            &bg,
            cal.as_ref(),
            &scored,
            no_score.as_deref(),
            &revised,
            &rivals,
            cli.json,
        )?;
        return Ok(match scored.passed {
            Some(true) => EXIT_OK,
            Some(false) => EXIT_THRESHOLD,
            None => EXIT_BELOW_FLOOR,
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

/// The calibration of the whole profile or of one register, never another's.
fn own_calibration<'a>(
    set: Option<&'a calibrate::CalibrationSet>,
    register: Option<&str>,
) -> Option<&'a calibrate::Calibration> {
    let (c, own) = set?.for_register(register);
    (register.is_none() || own).then_some(c)
}

/// What a draft is checked for copying from, and the archived documents that
/// --revises leaves out of it.
fn copying_check(
    cli: &Cli,
    ps: &store::ProfileStore,
    p: &profile::Profile,
    tagger: &tagger::Tagger<'_>,
) -> Result<(voice_analyzer_core::verbatim::Index, Vec<DocRecord>), Error> {
    if cli.revises.is_empty() {
        let stored = voice_analyzer_core::verbatim::Index::load(&ps.dir.join("verbatim.bin"));
        return Ok((stored, Vec::new()));
    }
    let revised = cli.revises.iter().map(|r| ingest::find(ps, r)).collect::<Result<Vec<_>, _>>()?;
    let mut docs = ps.manifest.list(&Filter {
        since: p.since.clone(),
        until: p.until.clone(),
        ..Default::default()
    })?;
    docs.retain(|d| !revised.iter().any(|r| r.sha == d.sha));
    let index = profile::copying_index(ps, &docs, tagger).map_err(|e| match e {
        Error::Io(..) => Error::Unsupported(format!(
            "--revises reads the archived writing, and some is missing ({e}). A profile keeps it \
             only when exported with --with-corpus"
        )),
        e => e,
    })?;
    Ok((index, revised))
}

/// Why a draft got no score. `cal` is the calibration that should have
/// produced one, if it exists.
fn no_score_reason(
    p: &profile::Profile,
    r: &score::Scored,
    cal: Option<&calibrate::Calibration>,
) -> String {
    if r.distances.words == 0 {
        return "the draft has no words to score".into();
    }
    if p.below_scoring_floor() {
        return format!(
            "profile holds {} documents / {} words, below the floor of 10 / 15,000",
            p.doc_count, p.word_count
        );
    }
    let notes = cal.map(|c| c.notes.join("; ")).unwrap_or_default();
    let detail = if notes.is_empty() {
        String::new()
    } else {
        format!(" ({notes})")
    };
    match &r.register_used {
        Some(t) => format!(
            "register '{t}' has no usable calibration of its own{detail}; add documents tagged \
             '{t}', or score against everything with --tag whole"
        ),
        None if cal.is_none() => "the profile has no calibration; run --rebuild".into(),
        None => format!("the profile's calibration is not usable{detail}"),
    }
}

fn choose_register(
    cli: &Cli,
    ps: &store::ProfileStore,
    p: &profile::Profile,
    text: Option<&str>,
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
        // With no text to match, nothing is nearest: the whole profile.
        "auto" => text.and_then(|text| {
            p.nearest_register(&features::extract(
                &voice_analyzer_core::doc::Doc::from_raw(text, opts, tagger),
                tagger,
            ))
            .map(|r| r.tag.clone())
        }),
        t => {
            if p.register(t).is_some() {
                Some(t.to_string())
            } else {
                let mut why = format!(
                    "register '{t}' is missing or too small; choose a ready register or 'whole'"
                );
                if cli.tag.is_empty() {
                    why.push_str(" with --default-register, or --tag for one command");
                }
                // Reading statistics is how to find out which registers are ready.
                if text.is_some() || !cli.tag.is_empty() {
                    return Err(Error::Unsupported(why));
                }
                eprintln!("{why}; showing the whole profile");
                None
            }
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
        if requested == "auto" && text.is_none() {
            "whole (auto needs a text to match)"
        } else if requested == "auto" {
            "nearest centroid using standardized scalar features"
        } else {
            requested
        }
    );
    Ok((chosen, selection))
}
