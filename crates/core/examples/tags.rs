fn main() {
    let t = voice_analyzer_core::tagger::embedded();
    let names: Vec<String> = (0..t.n_tags()).map(|i| format!("\"{}\"", t.tag_name(i as u16))).collect();
    println!("{}", names.join(", "));
}
