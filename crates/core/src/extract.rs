//! Getting prose out of the formats writing actually lives in (§5 step 2).
//!
//! D13's reasoning: a corpus you cannot build is worse than a dependency you do
//! not need. Most people's writing is not sitting in markdown — it is in Word
//! documents, PDFs and saved web pages, and requiring hand-conversion of an
//! archive is exactly the friction that stops a profile from ever reaching the
//! adequacy thresholds in §7.8.

use crate::error::{Error, Result};
use std::path::Path;

/// Formats handled without any optional dependency.
const PLAIN: &[&str] = &["txt", "md", "markdown", "mdown", "text", "rst", "org"];
const HTMLISH: &[&str] = &["html", "htm", "xhtml"];

pub fn is_supported(path: &Path) -> bool {
    match ext(path).as_deref() {
        Some(e) => {
            PLAIN.contains(&e)
                || HTMLISH.contains(&e)
                || (cfg!(feature = "docs") && matches!(e, "docx" | "pdf"))
        }
        None => false,
    }
}

pub fn ext(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase())
}

/// Extracts prose. Returns `Unsupported` with a name rather than a generic
/// failure, so the user knows which file to convert and to what.
pub fn text_of(path: &Path, bytes: &[u8]) -> Result<String> {
    match ext(path).as_deref() {
        Some(e) if PLAIN.contains(&e) => String::from_utf8(bytes.to_vec())
            .map_err(|_| Error::Unsupported(format!("{} is not valid UTF-8", path.display()))),
        Some(e) if HTMLISH.contains(&e) => Ok(html_to_text(&String::from_utf8_lossy(bytes))),
        #[cfg(feature = "docs")]
        Some("docx") => docx_to_text(bytes),
        #[cfg(feature = "docs")]
        Some("pdf") => pdf_to_text(bytes),
        #[cfg(not(feature = "docs"))]
        Some(e @ ("docx" | "pdf")) => Err(Error::Unsupported(format!(
            "{e} support was not compiled into this binary (build with --features docs)"
        ))),
        Some("doc") => Err(Error::Unsupported(
            "legacy .doc is not supported; re-save as .docx".into(),
        )),
        Some("rtf") => Err(Error::Unsupported(
            "rtf is not supported; convert with `textutil -convert txt file.rtf`".into(),
        )),
        Some(e) => Err(Error::Unsupported(format!("unsupported file type .{e}"))),
        None => Err(Error::Unsupported("file has no extension".into())),
    }
}

/// A deliberately small HTML-to-text pass.
///
/// Not a parser: a saved article only needs its furniture removed, its blocks
/// turned into the markdown the normalizer already understands, and entities
/// decoded. Pulling in a full HTML parser to do that would cost more than it
/// returns.
pub fn html_to_text(src: &str) -> String {
    // ASCII-only, so offsets into it are offsets into `src`.
    let lower = src.to_ascii_lowercase();
    let mut w = HtmlWriter::default();
    let mut i = 0usize;

    while i < src.len() {
        let Some(open) = src[i..].find('<') else {
            w.text(&src[i..]);
            break;
        };
        w.text(&src[i..i + open]);
        i += open;

        if lower[i..].starts_with("<!--") {
            i += lower[i..].find("-->").map_or(4, |end| end + 3);
            continue;
        }
        let is_tag = lower[i + 1..].starts_with(|c: char| c.is_ascii_alphabetic() || "/!?".contains(c));
        let Some(close) = lower[i..].find('>').filter(|_| is_tag) else {
            w.text("<");
            i += 1;
            continue;
        };
        let tag = &lower[i + 1..i + close];
        let closing = tag.starts_with('/');
        let name = tag.trim_start_matches('/');
        let name = &name[..name
            .find(|c: char| !c.is_ascii_alphanumeric())
            .unwrap_or(name.len())];
        i += close + 1;

        if !closing && matches!(name, "script" | "style" | "title" | "nav" | "footer" | "table") {
            let end = lower[i..].find(&format!("</{name}")).map(|e| i + e);
            // Header cells mark a table of data. Without them, or around another
            // table, it is page layout.
            let drop = name != "table"
                || end.is_some_and(|e| {
                    let body = &lower[i..e];
                    (body.contains("<th>") || body.contains("<th ")) && !body.contains("<table")
                });
            match end {
                Some(e) if drop => i = e,
                None if matches!(name, "script" | "style") => break,
                _ => {}
            }
        }
        if name == "pre" && !closing {
            let body = &lower[i..lower[i..].find("</pre").map_or(lower.len(), |e| i + e)];
            // A page that is mostly one <pre> is a plain-text letter or archive.
            w.prose_pre = body.len() * 2 > lower.len() && !body.contains("<code");
        }
        w.tag(name, closing);
    }
    w.finish()
}

#[derive(Default)]
struct HtmlWriter {
    out: String,
    /// Newlines owed before the next text, and the marker that opens its line.
    breaks: usize,
    marker: String,
    space: bool,
    quotes: usize,
    lists: usize,
    heading: bool,
    /// Length of `out` just after an inline code span's opening backtick.
    code: Option<usize>,
    pre: bool,
    prose_pre: bool,
}

impl HtmlWriter {
    fn flush(&mut self) {
        if !self.out.is_empty() || self.quotes > 0 {
            for _ in 0..self.breaks {
                self.out.push('\n');
                if self.quotes > 0 {
                    self.out.push_str("> ");
                }
            }
        }
        if self.space && self.breaks == 0 && !self.out.is_empty() {
            self.out.push(' ');
        }
        self.out.push_str(&std::mem::take(&mut self.marker));
        self.breaks = 0;
        self.space = false;
    }

    fn text(&mut self, raw: &str) {
        for c in decode_entities(raw).chars() {
            if self.pre && c == '\n' {
                self.breaks += 1;
            } else if c.is_whitespace() {
                self.space = true;
            } else if c != '`' || !((self.pre && !self.prose_pre) || self.code.is_some()) {
                self.flush();
                self.out.push(c);
            }
        }
    }

    fn block(&mut self, newlines: usize) {
        self.end_code();
        self.breaks = self.breaks.max(newlines);
    }

    fn end_code(&mut self) {
        match self.code.take() {
            Some(start) if start == self.out.len() => {
                self.out.pop();
            }
            Some(_) => self.out.push('`'),
            None => {}
        }
    }

    fn end_pre(&mut self) {
        if !self.prose_pre {
            self.breaks = 1;
            self.flush();
            self.out.push_str("```");
        }
        self.pre = false;
        self.breaks = 2;
    }

    fn tag(&mut self, name: &str, closing: bool) {
        if self.pre {
            match (name, closing) {
                ("pre", true) => self.end_pre(),
                ("br", _) | ("div" | "p" | "li" | "tr", true) => self.breaks += 1,
                _ => {}
            }
            return;
        }
        match name {
            "code" | "kbd" | "samp" if closing => self.end_code(),
            "code" | "kbd" | "samp" => {
                if self.code.is_none() {
                    self.flush();
                    self.out.push('`');
                    self.code = Some(self.out.len());
                }
            }
            "br" if self.heading => self.space = true,
            "br" => {
                self.end_code();
                self.breaks += 1;
            }
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                self.block(2);
                self.heading = !closing;
                self.marker = if closing { "" } else { "# " }.into();
            }
            "ul" | "ol" => {
                self.block(if self.lists > 0 { 1 } else { 2 });
                self.heading = false;
                self.marker.clear();
                self.lists = if closing { self.lists.saturating_sub(1) } else { self.lists + 1 };
            }
            "li" => {
                self.block(1);
                self.marker = if closing { "" } else { "- " }.into();
            }
            "blockquote" => {
                self.block(2);
                if closing {
                    // Blank lines after a quote must not carry its marker.
                    self.quotes = self.quotes.saturating_sub(1);
                } else {
                    self.quotes += 1;
                }
            }
            "pre" if !closing => {
                self.block(2);
                if !self.prose_pre {
                    self.marker.clear();
                    self.flush();
                    self.out.push_str("```");
                    self.breaks = 1;
                }
                self.pre = true;
            }
            // Word processors wrap each item's text in a paragraph.
            "p" | "div" if self.lists > 0 => self.block(1),
            "p" | "div" | "section" | "article" | "header" | "footer" | "nav" | "main" | "aside"
            | "figure" | "figcaption" | "hr" | "dl" | "dt" | "dd" | "table" | "tr" | "td" | "th"
            | "body" | "title" => {
                self.block(2);
                self.heading = false;
            }
            _ => {}
        }
    }

    fn finish(mut self) -> String {
        self.end_code();
        if self.pre {
            self.end_pre();
        }
        self.out.push('\n');
        self.out
    }
}

fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '&' {
            if let Some(semi) = chars[i..].iter().take(11).position(|c| *c == ';') {
                let entity: String = chars[i + 1..i + semi].iter().collect();
                let replacement = match entity.as_str() {
                    "amp" => Some("&".to_string()),
                    "lt" => Some("<".to_string()),
                    "gt" => Some(">".to_string()),
                    "quot" => Some("\"".to_string()),
                    "apos" | "#39" => Some("'".to_string()),
                    "nbsp" => Some(" ".to_string()),
                    "mdash" => Some("\u{2014}".to_string()),
                    "ndash" => Some("\u{2013}".to_string()),
                    "hellip" => Some("\u{2026}".to_string()),
                    "rsquo" => Some("\u{2019}".to_string()),
                    "lsquo" => Some("\u{2018}".to_string()),
                    "ldquo" => Some("\u{201C}".to_string()),
                    "rdquo" => Some("\u{201D}".to_string()),
                    e => e.strip_prefix('#').and_then(|n| {
                        let code = match n.strip_prefix(['x', 'X']) {
                            Some(hex) => u32::from_str_radix(hex, 16),
                            None => n.parse(),
                        };
                        code.ok().and_then(char::from_u32).map(String::from)
                    }),
                };
                if let Some(r) = replacement {
                    out.push_str(&r);
                    i += semi + 1;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

#[cfg(feature = "docs")]
fn docx_to_text(bytes: &[u8]) -> Result<String> {
    use quick_xml::events::Event;
    use std::io::Read;

    let reader = std::io::Cursor::new(bytes);
    let mut zip = zip::ZipArchive::new(reader)
        .map_err(|e| Error::Unsupported(format!("not a readable .docx: {e}")))?;
    let mut xml = String::new();
    zip.by_name("word/document.xml")
        .map_err(|_| Error::Unsupported("`.docx` has no word/document.xml".into()))?
        .read_to_string(&mut xml)
        .map_err(|e| Error::Unsupported(format!("could not read .docx body: {e}")))?;

    let mut parser = quick_xml::Reader::from_str(&xml);
    parser.config_mut().trim_text(false);
    let mut out = String::new();
    let mut buf = Vec::new();
    // `w:t` holds the runs of text; `w:p` is a paragraph and `w:br` a line
    // break. Everything else in the document is formatting.
    let mut in_text = false;
    loop {
        match parser.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => match e.name().as_ref() {
                b"w:t" => in_text = true,
                b"w:tab" => out.push('\t'),
                _ => {}
            },
            Ok(Event::End(e)) => match e.name().as_ref() {
                b"w:t" => in_text = false,
                b"w:p" => out.push_str("\n\n"),
                _ => {}
            },
            Ok(Event::Empty(e)) => {
                if matches!(e.name().as_ref(), b"w:br" | b"w:cr") {
                    out.push('\n');
                }
            }
            Ok(Event::Text(t)) if in_text => {
                out.push_str(&t.unescape().unwrap_or_default());
            }
            Ok(Event::Eof) => break,
            Err(e) => return Err(Error::Unsupported(format!("malformed .docx xml: {e}"))),
            _ => {}
        }
        buf.clear();
    }
    Ok(out)
}

#[cfg(feature = "docs")]
fn pdf_to_text(bytes: &[u8]) -> Result<String> {
    // PDFs carry no paragraph structure, only positioned text, so extraction
    // yields lines rather than paragraphs. Blank lines are inserted where a line
    // ends without sentence-final punctuation followed by one that starts a new
    // sentence -- a guess, but it keeps §6.5's paragraph statistics from
    // collapsing to one paragraph per document.
    let raw = pdf_extract::extract_text_from_mem(bytes)
        .map_err(|e| Error::Unsupported(format!("could not read pdf: {e}")))?;
    Ok(reflow_pdf(&raw))
}

#[cfg(feature = "docs")]
fn reflow_pdf(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let lines: Vec<&str> = raw.lines().map(str::trim).collect();
    for (i, line) in lines.iter().enumerate() {
        if line.is_empty() {
            out.push('\n');
            continue;
        }
        out.push_str(line);
        let ends_sentence = line.ends_with(['.', '!', '?', '"', ':']);
        let next_starts = lines
            .get(i + 1)
            .and_then(|l| l.chars().next())
            .map(|c| c.is_uppercase())
            .unwrap_or(false);
        if ends_sentence && next_starts {
            out.push_str("\n\n");
        } else {
            out.push(' ');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn html_becomes_readable_prose() {
        let src = r#"<html><head><style>p{color:red}</style>
            <script>var x = "not prose";</script></head>
            <body><h1>Title</h1><p>First paragraph &mdash; with an entity.</p>
            <p>Second&nbsp;paragraph &amp; more.</p></body></html>"#;
        let t = html_to_text(src);
        assert!(!t.contains("not prose"), "script contents leaked: {t}");
        assert!(!t.contains("color:red"), "style contents leaked: {t}");
        assert!(t.contains("First paragraph \u{2014} with an entity."), "{t}");
        assert!(t.contains("Second paragraph & more."), "{t}");
        assert!(!t.contains('<'), "tags survived: {t}");
        // Block elements produce paragraph breaks the segmenter can use.
        assert!(t.contains("\n\n"));
    }

    #[test]
    fn entity_decoding_handles_numeric_and_unknown() {
        assert_eq!(decode_entities("a &#65; b"), "a A b");
        assert_eq!(decode_entities("keep &notanentity; intact"), "keep &notanentity; intact");
        assert_eq!(decode_entities("5 &lt; 6 &amp;&amp; 7 &gt; 6"), "5 < 6 && 7 > 6");
    }

    #[test]
    fn unsupported_types_name_themselves_and_the_fix() {
        let e = text_of(&PathBuf::from("a.rtf"), b"x").unwrap_err();
        assert!(e.to_string().contains("textutil"), "{e}");
        let e = text_of(&PathBuf::from("a.doc"), b"x").unwrap_err();
        assert!(e.to_string().contains(".docx"), "{e}");
        let e = text_of(&PathBuf::from("a.pages"), b"x").unwrap_err();
        assert!(e.to_string().contains("pages"), "{e}");
    }

    #[test]
    fn plain_text_passes_through() {
        let t = text_of(&PathBuf::from("a.md"), b"# Hi\n\nSome text.").unwrap();
        assert_eq!(t, "# Hi\n\nSome text.");
        assert!(text_of(&PathBuf::from("a.txt"), &[0xff, 0xfe]).is_err());
    }

    #[test]
    fn supported_set_tracks_the_build() {
        assert!(is_supported(&PathBuf::from("a.md")));
        assert!(is_supported(&PathBuf::from("a.html")));
        assert!(!is_supported(&PathBuf::from("a.zip")));
        assert_eq!(is_supported(&PathBuf::from("a.pdf")), cfg!(feature = "docs"));
    }
}
