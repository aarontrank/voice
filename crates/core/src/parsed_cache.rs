//! Reusable parsed documents. Derived data; safe to discard, never exported.
use crate::{
    doc::Doc,
    error::{io, Result},
    store::{manifest::DocRecord, ProfileStore},
    tagger::Tagger,
};
fn path(store: &ProfileStore, d: &DocRecord) -> std::path::PathBuf {
    store.dir.join("cache").join(format!(
        "v1-{}-{}-{}-{}-{}.json",
        d.sha,
        crate::features::schema_version(),
        crate::tagger::TAGGER_VERSION,
        d.strip_quotes as u8,
        d.keep_code as u8
    ))
}
pub fn save(store: &ProfileStore, d: &DocRecord, doc: &Doc) -> Result<()> {
    let p = path(store, d);
    io(std::fs::create_dir_all(p.parent().unwrap()), &p)?;
    io(std::fs::write(&p, serde_json::to_vec(doc)?), &p)
}
pub fn load(store: &ProfileStore, d: &DocRecord, tagger: &Tagger<'_>) -> Result<Doc> {
    let p = path(store, d);
    if let Ok(bytes) = std::fs::read(&p) {
        if let Ok(doc) = serde_json::from_slice(&bytes) {
            return Ok(doc);
        }
    }
    let raw = store.read_raw(&d.sha, &d.ext)?;
    let text = crate::extract::text_of(std::path::Path::new(&format!("document.{}", d.ext)), &raw)?;
    let doc = Doc::from_raw(
        &text,
        &crate::normalize::Options {
            strip_quotes: d.strip_quotes,
            keep_code: d.keep_code,
        },
        tagger,
    );
    save(store, d, &doc)?;
    Ok(doc)
}
