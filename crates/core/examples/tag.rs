//! Diagnostic: tag whitespace-separated tokens from argv or stdin.
//!   cargo run --release -p voice_analyzer_core --features embedded-model --example tag -- "your text here"
use std::io::Read;
use voice_analyzer_core::tagger::embedded;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let text = if args.is_empty() {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).unwrap_or_default();
        s
    } else {
        args.join(" ")
    };
    let tagger = embedded();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let words: Vec<&str> = line.split_whitespace().collect();
        let tags = tagger.tag(&words);
        let pairs: Vec<String> = words
            .iter()
            .zip(tags.iter())
            .map(|(w, t)| format!("{}/{}", w, tagger.tag_name(*t)))
            .collect();
        println!("{}", pairs.join(" "));
    }
}
