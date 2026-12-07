//! The document index: what has been ingested, with what metadata.

use crate::error::Result;
use rusqlite::{params, Connection};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct DocRecord {
    pub sha: String,
    pub source: String,
    pub title: String,
    pub tags: Vec<String>,
    pub date: String,
    pub words: u64,
    pub sentences: u64,
    pub added_at: String,
    pub row: i64,
    pub too_short: bool,
    /// Extension of the archived original. Stored rather than derived from the
    /// source path, which has no extension often enough to matter.
    pub ext: String,
    /// Normalization options this document was ingested under, so a rebuild
    /// reproduces it exactly rather than re-deriving it under the defaults.
    pub strip_quotes: bool,
    pub keep_code: bool,
}

#[derive(Default, Clone)]
pub struct Filter {
    pub since: Option<String>,
    pub until: Option<String>,
    pub tag: Option<String>,
    pub include_short: bool,
}

pub struct Manifest {
    conn: Connection,
}

impl Manifest {
    pub fn open(path: &Path) -> Result<Manifest> {
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS docs (
                sha        TEXT PRIMARY KEY,
                source     TEXT NOT NULL,
                title      TEXT NOT NULL DEFAULT '',
                tags       TEXT NOT NULL DEFAULT '',
                date       TEXT NOT NULL DEFAULT '',
                words      INTEGER NOT NULL DEFAULT 0,
                sentences  INTEGER NOT NULL DEFAULT 0,
                added_at   TEXT NOT NULL DEFAULT '',
                row        INTEGER NOT NULL DEFAULT -1,
                too_short  INTEGER NOT NULL DEFAULT 0,
                ext          TEXT    NOT NULL DEFAULT 'txt',
                strip_quotes INTEGER NOT NULL DEFAULT 1,
                keep_code    INTEGER NOT NULL DEFAULT 0
             );
             CREATE INDEX IF NOT EXISTS docs_date ON docs(date);
             CREATE INDEX IF NOT EXISTS docs_row  ON docs(row);
             CREATE TABLE IF NOT EXISTS meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
             );",
        )?;
        let m = Manifest { conn };
        m.migrate()?;
        Ok(m)
    }

    /// Adds columns introduced after a store was first created. Cheap, and it
    /// means an existing archive never has to be thrown away to pick up a
    /// manifest change.
    fn migrate(&self) -> Result<()> {
        let mut have: Vec<String> = Vec::new();
        {
            let mut stmt = self.conn.prepare("PRAGMA table_info(docs)")?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
            for r in rows {
                have.push(r?);
            }
        }
        for (col, decl) in [
            ("ext", "TEXT NOT NULL DEFAULT 'txt'"),
            ("strip_quotes", "INTEGER NOT NULL DEFAULT 1"),
            ("keep_code", "INTEGER NOT NULL DEFAULT 0"),
        ] {
            if !have.iter().any(|c| c == col) {
                self.conn
                    .execute(&format!("ALTER TABLE docs ADD COLUMN {col} {decl}"), [])?;
            }
        }
        // `remap_rows` used to give every short document row 0. Looked for first
        // because an UPDATE takes the write lock even when it changes nothing.
        let damaged = "too_short = 1 AND row >= 0";
        let found: bool = self.conn.query_row(
            &format!("SELECT EXISTS (SELECT 1 FROM docs WHERE {damaged})"),
            [],
            |r| r.get(0),
        )?;
        if found {
            self.conn
                .execute(&format!("UPDATE docs SET row = -1 WHERE {damaged}"), [])?;
        }
        Ok(())
    }

    /// Folds the write-ahead log back into the main database file.
    ///
    /// Required before copying the file anywhere. In WAL mode recent commits
    /// live in `manifest.sqlite-wal`, so a bundle that copies only
    /// `manifest.sqlite` gets a database that opens cleanly and is empty — the
    /// export appears to work and the imported profile has no documents.
    pub fn checkpoint(&self) -> Result<()> {
        self.conn
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(()),
                other => Err(other),
            })?;
        Ok(())
    }

    pub fn contains(&self, sha: &str) -> Result<bool> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM docs WHERE sha = ?1",
            params![sha],
            |r| r.get(0),
        )?;
        Ok(n > 0)
    }

    pub fn insert(&self, d: &DocRecord) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO docs
             (sha, source, title, tags, date, words, sentences, added_at, row, too_short,
              ext, strip_quotes, keep_code)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)",
            params![
                d.sha,
                d.source,
                d.title,
                d.tags.join(","),
                d.date,
                d.words as i64,
                d.sentences as i64,
                d.added_at,
                d.row,
                d.too_short as i64,
                d.ext,
                d.strip_quotes as i64,
                d.keep_code as i64,
            ],
        )?;
        Ok(())
    }

    fn row_to_record(r: &rusqlite::Row<'_>) -> rusqlite::Result<DocRecord> {
        let tags: String = r.get(3)?;
        Ok(DocRecord {
            sha: r.get(0)?,
            source: r.get(1)?,
            title: r.get(2)?,
            tags: tags
                .split(',')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect(),
            date: r.get(4)?,
            words: r.get::<_, i64>(5)? as u64,
            sentences: r.get::<_, i64>(6)? as u64,
            added_at: r.get(7)?,
            row: r.get(8)?,
            too_short: r.get::<_, i64>(9)? != 0,
            ext: r.get(10)?,
            strip_quotes: r.get::<_, i64>(11)? != 0,
            keep_code: r.get::<_, i64>(12)? != 0,
        })
    }

    /// Documents matching a filter, ordered by date then sha so results are
    /// stable across runs regardless of insertion order (§14 determinism).
    pub fn list(&self, f: &Filter) -> Result<Vec<DocRecord>> {
        let mut sql = String::from(
            "SELECT sha, source, title, tags, date, words, sentences, added_at, row, too_short, ext, strip_quotes, keep_code \
             FROM docs WHERE 1=1",
        );
        if !f.include_short {
            sql.push_str(" AND too_short = 0");
        }
        if f.since.is_some() {
            sql.push_str(" AND date >= :since");
        }
        if f.until.is_some() {
            sql.push_str(" AND date <= :until");
        }
        if f.tag.is_some() {
            sql.push_str(" AND (',' || tags || ',') LIKE :tag");
        }
        sql.push_str(" ORDER BY date, sha");

        let mut stmt = self.conn.prepare(&sql)?;
        let mut named: Vec<(&str, &dyn rusqlite::ToSql)> = Vec::new();
        let tag_pat;
        if let Some(s) = &f.since {
            named.push((":since", s));
        }
        if let Some(u) = &f.until {
            named.push((":until", u));
        }
        if let Some(t) = &f.tag {
            tag_pat = format!("%,{t},%");
            named.push((":tag", &tag_pat));
        }
        let rows = stmt.query_map(named.as_slice(), Self::row_to_record)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn get(&self, sha: &str) -> Result<Option<DocRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT sha, source, title, tags, date, words, sentences, added_at, row, too_short, ext, strip_quotes, keep_code \
             FROM docs WHERE sha = ?1",
        )?;
        let mut rows = stmt.query_map(params![sha], Self::row_to_record)?;
        match rows.next() {
            Some(r) => Ok(Some(r?)),
            None => Ok(None),
        }
    }

    /// Resolves a sha prefix or a source path to a full sha.
    pub fn resolve(&self, needle: &str) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT sha FROM docs WHERE sha LIKE ?1 || '%' OR source = ?2 ORDER BY sha",
        )?;
        let rows = stmt.query_map(params![needle, needle], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn remove(&self, sha: &str) -> Result<()> {
        self.conn
            .execute("DELETE FROM docs WHERE sha = ?1", params![sha])?;
        Ok(())
    }

    pub fn remap_rows(&self, mapping: &[(usize, usize)]) -> Result<()> {
        // Two passes through a negative staging range: rewriting rows in place
        // would transiently collide with rows not yet moved. The range starts at
        // -2 because -1 marks a document with no vector.
        let tx = self.conn.unchecked_transaction()?;
        for (old, new) in mapping {
            tx.execute(
                "UPDATE docs SET row = ?1 WHERE row = ?2",
                params![-(*new as i64) - 2, *old as i64],
            )?;
        }
        tx.execute("UPDATE docs SET row = -row - 2 WHERE row < -1", [])?;
        tx.commit()?;
        Ok(())
    }

    pub fn totals(&self) -> Result<(usize, u64)> {
        let (docs, words): (i64, Option<i64>) = self.conn.query_row(
            "SELECT COUNT(*), SUM(words) FROM docs WHERE too_short = 0",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        Ok((docs as usize, words.unwrap_or(0) as u64))
    }

    pub fn tag_counts(&self) -> Result<Vec<(String, usize, u64)>> {
        let docs = self.list(&Filter::default())?;
        let mut map: std::collections::BTreeMap<String, (usize, u64)> =
            std::collections::BTreeMap::new();
        for d in docs {
            for t in d.tags {
                let e = map.entry(t).or_insert((0, 0));
                e.0 += 1;
                e.1 += d.words;
            }
        }
        Ok(map.into_iter().map(|(k, (c, w))| (k, c, w)).collect())
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn meta(&self, key: &str) -> Result<Option<String>> {
        let mut stmt = self.conn.prepare("SELECT value FROM meta WHERE key = ?1")?;
        let mut rows = stmt.query_map(params![key], |r| r.get::<_, String>(0))?;
        match rows.next() {
            Some(v) => Ok(Some(v?)),
            None => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(sha: &str, date: &str, tags: &[&str], words: u64) -> DocRecord {
        DocRecord {
            sha: sha.into(),
            source: format!("/tmp/{sha}.md"),
            title: sha.into(),
            tags: tags.iter().map(|s| s.to_string()).collect(),
            date: date.into(),
            words,
            sentences: 10,
            added_at: "2026-08-27".into(),
            row: 0,
            too_short: false,
            ext: "md".into(),
            strip_quotes: true,
            keep_code: false,
        }
    }

    fn mem() -> Manifest {
        let m = Manifest::open(Path::new(":memory:")).unwrap();
        m.insert(&rec("aaa", "2020-01-01", &["email"], 100)).unwrap();
        m.insert(&rec("bbb", "2024-06-15", &["essay", "blog"], 500))
            .unwrap();
        m.insert(&rec("ccc", "2026-02-02", &["essay"], 900)).unwrap();
        m
    }

    #[test]
    fn insert_and_totals() {
        let m = mem();
        assert_eq!(m.totals().unwrap(), (3, 1500));
        assert!(m.contains("aaa").unwrap());
        assert!(!m.contains("zzz").unwrap());
    }

    #[test]
    fn date_filtering_is_a_range_scan() {
        let m = mem();
        let f = Filter {
            since: Some("2024-01-01".into()),
            ..Default::default()
        };
        let got: Vec<String> = m.list(&f).unwrap().into_iter().map(|d| d.sha).collect();
        assert_eq!(got, vec!["bbb", "ccc"]);

        let f = Filter {
            since: Some("2021-01-01".into()),
            until: Some("2025-01-01".into()),
            ..Default::default()
        };
        assert_eq!(m.list(&f).unwrap().len(), 1);
    }

    #[test]
    fn tag_filtering_matches_whole_tags_only() {
        let m = mem();
        let f = Filter {
            tag: Some("essay".into()),
            ..Default::default()
        };
        assert_eq!(m.list(&f).unwrap().len(), 2);
        // "essa" must not match "essay"
        let f = Filter {
            tag: Some("essa".into()),
            ..Default::default()
        };
        assert_eq!(m.list(&f).unwrap().len(), 0);
    }

    #[test]
    fn resolve_by_sha_prefix_or_path() {
        let m = mem();
        assert_eq!(m.resolve("bb").unwrap(), vec!["bbb"]);
        assert_eq!(m.resolve("/tmp/ccc.md").unwrap(), vec!["ccc"]);
        assert!(m.resolve("nope").unwrap().is_empty());
    }

    #[test]
    fn remap_rows_survives_overlapping_moves() {
        let m = Manifest::open(Path::new(":memory:")).unwrap();
        for (i, sha) in ["a", "b", "c"].iter().enumerate() {
            let mut r = rec(sha, "2024-01-01", &[], 10);
            r.row = i as i64;
            m.insert(&r).unwrap();
        }
        // Dropping row 0 shifts 1->0 and 2->1, which overlaps in place.
        m.remove("a").unwrap();
        m.remap_rows(&[(1, 0), (2, 1)]).unwrap();
        assert_eq!(m.get("b").unwrap().unwrap().row, 0);
        assert_eq!(m.get("c").unwrap().unwrap().row, 1);
    }
}
