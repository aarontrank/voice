//! Dates as `YYYY-MM-DD` strings.
//!
//! Deliberately not a date library. Everything the tool does with dates is
//! range filtering for `--since`/`--until` (§7.7), and ISO-8601 strings compare
//! lexicographically in exactly the right order, so a dependency would buy
//! nothing.

use std::time::{SystemTime, UNIX_EPOCH};

/// Days since epoch to (year, month, day). Howard Hinnant's civil_from_days.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as i64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

pub fn from_unix_secs(secs: i64) -> String {
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    format!("{y:04}-{m:02}-{d:02}")
}

pub fn from_system_time(t: SystemTime) -> String {
    let secs = t
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    from_unix_secs(secs)
}

pub fn today() -> String {
    from_system_time(SystemTime::now())
}

/// Accepts only `YYYY-MM-DD`. Anything looser would make range comparisons wrong
/// in ways that are hard to notice.
pub fn is_valid(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..].iter().all(u8::is_ascii_digit)
        && (1..=12).contains(&s[5..7].parse::<u32>().unwrap_or(0))
        && (1..=31).contains(&s[8..].parse::<u32>().unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_conversions() {
        assert_eq!(from_unix_secs(0), "1970-01-01");
        assert_eq!(from_unix_secs(86_400), "1970-01-02");
        assert_eq!(from_unix_secs(1_000_000_000), "2001-09-09");
        assert_eq!(from_unix_secs(1_700_000_000), "2023-11-14");
    }

    #[test]
    fn validation() {
        assert!(is_valid("2026-08-27"));
        assert!(!is_valid("2026-8-27"));
        assert!(!is_valid("2026-13-01"));
        assert!(!is_valid("not-a-date"));
        assert!(!is_valid("2026-08-27T10:00:00"));
    }

    #[test]
    fn dates_sort_as_dates() {
        let mut v = vec!["2026-01-02", "2025-12-31", "2026-01-10"];
        v.sort();
        assert_eq!(v, vec!["2025-12-31", "2026-01-02", "2026-01-10"]);
    }
}
