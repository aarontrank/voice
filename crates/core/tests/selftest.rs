//! The self-test is what stands between a broken build and silently wrong
//! numbers, so it needs to be covered like any other behaviour.
#![cfg(all(feature = "embedded-model", feature = "embedded-background"))]

#[test]
fn self_test_passes_on_this_build() {
    let r = voice_analyzer_core::selftest::run();
    for c in &r.checks {
        println!("{} {} — {}", if c.ok { "PASS" } else { "FAIL" }, c.name, c.detail);
    }
    assert!(
        r.passed(),
        "{} of {} self-test checks failed",
        r.failures(),
        r.checks.len()
    );
    assert!(r.checks.len() >= 12, "self-test lost coverage");
}

#[test]
fn self_test_cleans_up_after_itself() {
    // Asserted on the directory this run actually used: counting matching
    // directories races with any concurrent run, including the other test in
    // this file.
    let r = voice_analyzer_core::selftest::run();
    assert!(!r.workdir.as_os_str().is_empty(), "no workdir reported");
    assert!(
        !r.workdir.exists(),
        "self-test left {} behind",
        r.workdir.display()
    );
}
