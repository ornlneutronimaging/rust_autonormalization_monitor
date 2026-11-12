//! Read/write access to the shared auto-normalization configuration file
//! (`autoreduction.cfg`). The file is simple `key: value` YAML, e.g.:
//!
//! ```text
//! user_autoreduction_config_file: /SNS/VENUS/IPTS-xxx/.../config.h5
//! activate: false
//! ipts: IPTS-36967
//! last_modified: '2026-07-18 08:43:47'
//! last_modified_by: j35
//! rolling_combine: false
//! live_reduction: false
//! live_open_beams: false
//! combine_consecutive: false
//! ```
//!
//! `rolling_combine` and `live_reduction` are the opt-in flags of this
//! tool's two normalization sections: only when `rolling_combine` is true
//! does the auto normalization also fire the rolling combine & compare
//! window normalizations, and only when `live_reduction` is true does it
//! normalize every upcoming run on its own from here. `live_open_beams` is
//! independent of either: only when true does the tool itself replace the
//! configuration's open beams by the newest complete, consecutive
//! open-beam run(s) landed after them, as soon as they land — no manual
//! "⇄ replace by…" needed. `combine_consecutive` is independent too: only
//! when true are consecutive sample runs acquired with the same settings
//! normalized together (each new run of a series combined with the runs
//! of the series before it). The notebook does not know those keys (it
//! rewrites the file without them), so a missing key means false — nothing
//! fires from this tool unless the box is checked.
//!
//! Only the toggled line is rewritten when a flag changes (plus the
//! `last_modified`/`last_modified_by` bookkeeping lines the file already
//! carries); every other line is preserved byte-for-byte. The file is
//! rewritten in place (truncate + write, not temp + rename) so the inode and
//! its group/ACL permissions on the shared filesystem are kept.

use std::fs;
use std::path::Path;

/// Key of the rolling combine & compare opt-in flag.
pub const ROLLING_COMBINE_KEY: &str = "rolling_combine";
/// Key of the live reduction (per-run normalization) opt-in flag.
pub const LIVE_REDUCTION_KEY: &str = "live_reduction";
/// Key of the live open-beams (automatic OB replacement) opt-in flag.
pub const LIVE_OPEN_BEAMS_KEY: &str = "live_open_beams";
/// Key of the combine-consecutive-runs opt-in flag.
pub const COMBINE_CONSECUTIVE_KEY: &str = "combine_consecutive";

/// Snapshot of the configuration file, keeping the raw key order for display.
#[derive(Clone, Debug, Default)]
pub struct AutoNormConfig {
    /// Parsed value of the `activate` flag.
    pub activate: bool,
    /// Parsed value of the `rolling_combine` opt-in flag (false when the
    /// key is absent).
    pub rolling_combine: bool,
    /// Parsed value of the `live_reduction` opt-in flag (false when the
    /// key is absent).
    pub live_reduction: bool,
    /// Parsed value of the `live_open_beams` opt-in flag (false when the
    /// key is absent).
    pub live_open_beams: bool,
    /// Parsed value of the `combine_consecutive` opt-in flag (false when
    /// the key is absent).
    pub combine_consecutive: bool,
    /// All `key: value` pairs in file order (values with quotes stripped),
    /// for read-only display in the UI.
    pub entries: Vec<(String, String)>,
}

/// Split a `key: value` line; returns `None` for blanks/comments.
fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let (key, value) = trimmed.split_once(':')?;
    Some((key.trim(), value.trim()))
}

/// `True`, `true`, `1`, `yes`, `on` → true (the file historically mixes
/// Python-style `True` and YAML `true`).
fn parse_bool(value: &str) -> bool {
    matches!(
        value.trim_matches(|c| c == '\'' || c == '"').to_ascii_lowercase().as_str(),
        "true" | "1" | "yes" | "on"
    )
}

/// Read and parse the configuration file.
pub fn read(path: &Path) -> Result<AutoNormConfig, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut cfg = AutoNormConfig::default();
    let mut saw_activate = false;
    for line in content.lines() {
        if let Some((key, value)) = split_key_value(line) {
            if key == "activate" {
                cfg.activate = parse_bool(value);
                saw_activate = true;
            } else if key == ROLLING_COMBINE_KEY {
                cfg.rolling_combine = parse_bool(value);
            } else if key == LIVE_REDUCTION_KEY {
                cfg.live_reduction = parse_bool(value);
            } else if key == LIVE_OPEN_BEAMS_KEY {
                cfg.live_open_beams = parse_bool(value);
            } else if key == COMBINE_CONSECUTIVE_KEY {
                cfg.combine_consecutive = parse_bool(value);
            }
            cfg.entries.push((
                key.to_owned(),
                value.trim_matches(|c| c == '\'' || c == '"').to_owned(),
            ));
        }
    }
    if !saw_activate {
        return Err(format!("no 'activate' flag found in {}", path.display()));
    }
    Ok(cfg)
}

impl AutoNormConfig {
    /// Value of `key` as displayed (quotes stripped), if present.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

/// Set `key` to `value` in the file, updating the `last_modified` /
/// `last_modified_by` bookkeeping lines if present. All other lines are
/// preserved unchanged. Errors if `key` is not already in the file (this
/// tool only edits the notebook's fields, it never adds new ones).
pub fn set_value(path: &Path, key: &str, value: &str) -> Result<(), String> {
    set_value_impl(path, key, value, false)
}

/// Like [`set_value`], but appends the `key: value` line when the key is
/// not in the file yet (for the keys this tool owns, which the notebook
/// drops when it rewrites the file).
pub fn set_or_append_value(path: &Path, key: &str, value: &str) -> Result<(), String> {
    set_value_impl(path, key, value, true)
}

fn set_value_impl(path: &Path, key: &str, value: &str, append: bool) -> Result<(), String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let user = std::env::var("USER").unwrap_or_else(|_| "unknown".to_owned());
    let now = chrono::Local::now().format("%Y-%m-%d %H:%M:%S");

    let mut saw_key = false;
    let mut lines: Vec<String> = Vec::new();
    for line in content.lines() {
        match split_key_value(line) {
            Some((k, _)) if k == key => {
                lines.push(format!("{key}: {value}"));
                saw_key = true;
            }
            Some(("last_modified", _)) => lines.push(format!("last_modified: '{now}'")),
            Some(("last_modified_by", _)) => lines.push(format!("last_modified_by: {user}")),
            _ => lines.push(line.to_owned()),
        }
    }
    if !saw_key {
        if !append {
            return Err(format!("no '{key}' field found in {}", path.display()));
        }
        lines.push(format!("{key}: {value}"));
    }

    let mut new_content = lines.join("\n");
    new_content.push('\n');
    fs::write(path, new_content).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// Can the current user write (or, when it does not exist yet, create) the
/// shared configuration file? Only the instrument team can: for everybody
/// else the file is read-only, and the tool must not offer what it cannot
/// save. Checked with `access(2)`, so nothing is touched on disk.
pub fn is_writable(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    // The file itself, or the closest existing folder it would be created in.
    let target = if path.exists() {
        Some(path)
    } else {
        path.ancestors().skip(1).find(|p| p.is_dir())
    };
    let Some(target) = target else {
        return false;
    };
    let Ok(c_path) = std::ffi::CString::new(target.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `c_path` is a valid NUL-terminated string for the call.
    unsafe { libc::access(c_path.as_ptr(), libc::W_OK) == 0 }
}

/// Set the `activate` flag (written as lowercase `true`/`false`).
pub fn set_activate(path: &Path, activate: bool) -> Result<(), String> {
    set_value(path, "activate", if activate { "true" } else { "false" })
}

/// Set the `rolling_combine` opt-in flag, adding the line when the file
/// (written by the notebook) does not carry it yet.
pub fn set_rolling_combine(path: &Path, enabled: bool) -> Result<(), String> {
    set_or_append_value(
        path,
        ROLLING_COMBINE_KEY,
        if enabled { "true" } else { "false" },
    )
}

/// Set the `live_reduction` opt-in flag, adding the line when the file
/// (written by the notebook) does not carry it yet.
pub fn set_live_reduction(path: &Path, enabled: bool) -> Result<(), String> {
    set_or_append_value(
        path,
        LIVE_REDUCTION_KEY,
        if enabled { "true" } else { "false" },
    )
}

/// Set the `live_open_beams` opt-in flag, adding the line when the file
/// (written by the notebook) does not carry it yet.
pub fn set_live_open_beams(path: &Path, enabled: bool) -> Result<(), String> {
    set_or_append_value(
        path,
        LIVE_OPEN_BEAMS_KEY,
        if enabled { "true" } else { "false" },
    )
}

/// Set the `combine_consecutive` opt-in flag, adding the line when the
/// file (written by the notebook) does not carry it yet.
pub fn set_combine_consecutive(path: &Path, enabled: bool) -> Result<(), String> {
    set_or_append_value(
        path,
        COMBINE_CONSECUTIVE_KEY,
        if enabled { "true" } else { "false" },
    )
}

/// This tool's opt-in flags, as one value to pass around.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptIns {
    pub rolling_combine: bool,
    pub live_reduction: bool,
    pub live_open_beams: bool,
    pub combine_consecutive: bool,
}

/// (Re)write the whole configuration file with the 5-key schema the
/// normalization notebook uses (`register_config_for_autoreduction`) plus
/// this tool's opt-in flags, creating the parent folder / file if needed.
pub fn write_full(
    path: &Path,
    ipts: &str,
    config_file: &str,
    activate: bool,
    opt_ins: OptIns,
) -> Result<(), String> {
    let OptIns {
        rolling_combine,
        live_reduction,
        live_open_beams,
        combine_consecutive,
    } = opt_ins;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let user = std::env::var("USER").unwrap_or_else(|_| "unknown".to_owned());
    let now = chrono::Local::now().format("%Y-%m-%d %H:%M:%S");
    let content = format!(
        "user_autoreduction_config_file: {config_file}\n\
         activate: {activate}\n\
         ipts: {ipts}\n\
         last_modified: '{now}'\n\
         last_modified_by: {user}\n\
         {ROLLING_COMBINE_KEY}: {rolling_combine}\n\
         {LIVE_REDUCTION_KEY}: {live_reduction}\n\
         {LIVE_OPEN_BEAMS_KEY}: {live_open_beams}\n\
         {COMBINE_CONSECUTIVE_KEY}: {combine_consecutive}\n"
    );
    fs::write(path, content).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\
user_autoreduction_config_file: /SNS/VENUS/IPTS-1/shared/autoreduce/configs/config.h5
activate: false
ipts: IPTS-36967
last_modified: '2026-07-18 08:43:47'
last_modified_by: j35
";

    fn write_sample(dir: &Path) -> std::path::PathBuf {
        let path = dir.join("autoreduction.cfg");
        fs::write(&path, SAMPLE).unwrap();
        path
    }

    #[test]
    fn is_writable_follows_the_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join("anm_test_writable");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = write_sample(&dir);
        assert!(is_writable(&path));
        // Not there yet, in a folder it can be created in.
        assert!(is_writable(&dir.join("sub/autoreduction.cfg")));
        fs::set_permissions(&path, fs::Permissions::from_mode(0o444)).unwrap();
        assert!(!is_writable(&path));
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
        assert!(!is_writable(&dir.join("sub/autoreduction.cfg")));
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_parses_flag_and_entries() {
        let dir = std::env::temp_dir().join("anm_test_read");
        fs::create_dir_all(&dir).unwrap();
        let path = write_sample(&dir);
        let cfg = read(&path).unwrap();
        assert!(!cfg.activate);
        // No `rolling_combine` line (notebook-written file) → opted out.
        assert!(!cfg.rolling_combine);
        assert_eq!(cfg.entries.len(), 5);
        assert_eq!(cfg.entries[2], ("ipts".to_owned(), "IPTS-36967".to_owned()));
        // Quotes are stripped for display.
        assert_eq!(cfg.entries[3].1, "2026-07-18 08:43:47");
    }

    #[test]
    fn python_style_true_is_accepted() {
        let dir = std::env::temp_dir().join("anm_test_pytrue");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("autoreduction.cfg");
        fs::write(&path, "activate: True\n").unwrap();
        assert!(read(&path).unwrap().activate);
    }

    #[test]
    fn set_activate_flips_flag_and_preserves_other_lines() {
        let dir = std::env::temp_dir().join("anm_test_write");
        fs::create_dir_all(&dir).unwrap();
        let path = write_sample(&dir);
        set_activate(&path, true).unwrap();
        let cfg = read(&path).unwrap();
        assert!(cfg.activate);
        let content = fs::read_to_string(&path).unwrap();
        // Untouched lines are preserved byte-for-byte.
        assert!(content.contains(
            "user_autoreduction_config_file: /SNS/VENUS/IPTS-1/shared/autoreduce/configs/config.h5"
        ));
        assert!(content.contains("ipts: IPTS-36967"));
        // Bookkeeping lines were rewritten (timestamp changed, still quoted).
        assert!(content.contains("last_modified: '2026-"));
        assert!(!content.contains("last_modified: '2026-07-18 08:43:47'"));
    }

    #[test]
    fn set_value_updates_ipts() {
        let dir = std::env::temp_dir().join("anm_test_ipts");
        fs::create_dir_all(&dir).unwrap();
        let path = write_sample(&dir);
        set_value(&path, "ipts", "IPTS-99999").unwrap();
        let cfg = read(&path).unwrap();
        assert_eq!(cfg.get("ipts"), Some("IPTS-99999"));
        // Other fields untouched, flag unchanged.
        assert!(!cfg.activate);
        // Unknown keys are rejected, nothing is appended.
        assert!(set_value(&path, "not_a_key", "x").is_err());
        assert!(read(&path).unwrap().get("not_a_key").is_none());
    }

    #[test]
    fn write_full_creates_the_file_with_the_notebook_schema() {
        let dir = std::env::temp_dir().join("anm_test_write_full/sub");
        let _ = fs::remove_dir_all(std::env::temp_dir().join("anm_test_write_full"));
        let path = dir.join("autoreduction.cfg");
        write_full(
            &path,
            "IPTS-36967",
            "/tmp/config.h5",
            true,
            OptIns {
                rolling_combine: true,
                ..OptIns::default()
            },
        )
        .unwrap();
        let cfg = read(&path).unwrap();
        assert!(cfg.activate);
        assert!(cfg.rolling_combine);
        assert!(!cfg.live_reduction);
        assert!(!cfg.live_open_beams);
        assert_eq!(cfg.get("ipts"), Some("IPTS-36967"));
        assert_eq!(cfg.get("user_autoreduction_config_file"), Some("/tmp/config.h5"));
        assert!(cfg.get("last_modified").is_some());
    }

    #[test]
    fn rolling_combine_is_appended_then_toggled_in_place() {
        let dir = std::env::temp_dir().join("anm_test_rolling");
        fs::create_dir_all(&dir).unwrap();
        let path = write_sample(&dir);
        // Opt in: the key is not in the notebook's file → appended.
        set_rolling_combine(&path, true).unwrap();
        let cfg = read(&path).unwrap();
        assert!(cfg.rolling_combine);
        assert!(!cfg.activate);
        assert_eq!(cfg.entries.len(), 6);
        assert_eq!(cfg.entries[5].0, "rolling_combine");
        // Opt out: the existing line is rewritten, nothing duplicated.
        set_rolling_combine(&path, false).unwrap();
        let cfg = read(&path).unwrap();
        assert!(!cfg.rolling_combine);
        assert_eq!(cfg.entries.len(), 6);
        let content = fs::read_to_string(&path).unwrap();
        assert_eq!(content.matches("rolling_combine").count(), 1);
        assert!(content.contains("ipts: IPTS-36967"));
    }

    #[test]
    fn live_reduction_is_appended_then_toggled_in_place() {
        let dir = std::env::temp_dir().join("anm_test_live");
        fs::create_dir_all(&dir).unwrap();
        let path = write_sample(&dir);
        // Absent in the notebook's file → opted out.
        assert!(!read(&path).unwrap().live_reduction);
        set_live_reduction(&path, true).unwrap();
        let cfg = read(&path).unwrap();
        assert!(cfg.live_reduction);
        assert!(!cfg.rolling_combine);
        assert_eq!(cfg.entries[5].0, "live_reduction");
        set_live_reduction(&path, false).unwrap();
        let cfg = read(&path).unwrap();
        assert!(!cfg.live_reduction);
        let content = fs::read_to_string(&path).unwrap();
        assert_eq!(content.matches("live_reduction").count(), 1);
    }

    #[test]
    fn live_open_beams_is_appended_then_toggled_in_place() {
        let dir = std::env::temp_dir().join("anm_test_live_ob");
        fs::create_dir_all(&dir).unwrap();
        let path = write_sample(&dir);
        // Absent in the notebook's file → opted out.
        assert!(!read(&path).unwrap().live_open_beams);
        set_live_open_beams(&path, true).unwrap();
        let cfg = read(&path).unwrap();
        assert!(cfg.live_open_beams);
        assert!(!cfg.rolling_combine);
        assert!(!cfg.live_reduction);
        assert_eq!(cfg.entries[5].0, "live_open_beams");
        set_live_open_beams(&path, false).unwrap();
        let cfg = read(&path).unwrap();
        assert!(!cfg.live_open_beams);
        let content = fs::read_to_string(&path).unwrap();
        assert_eq!(content.matches("live_open_beams").count(), 1);
    }

    #[test]
    fn combine_consecutive_is_appended_then_toggled_in_place() {
        let dir = std::env::temp_dir().join("anm_test_combine_consecutive");
        fs::create_dir_all(&dir).unwrap();
        let path = write_sample(&dir);
        assert!(!read(&path).unwrap().combine_consecutive);
        set_combine_consecutive(&path, true).unwrap();
        let cfg = read(&path).unwrap();
        assert!(cfg.combine_consecutive);
        assert!(!cfg.live_open_beams);
        assert_eq!(cfg.entries[5].0, "combine_consecutive");
        set_combine_consecutive(&path, false).unwrap();
        assert!(!read(&path).unwrap().combine_consecutive);
        let content = fs::read_to_string(&path).unwrap();
        assert_eq!(content.matches("combine_consecutive").count(), 1);
        // write_full carries the flag too.
        write_full(
            &path,
            "IPTS-1",
            "/tmp/c.h5",
            false,
            OptIns {
                combine_consecutive: true,
                ..OptIns::default()
            },
        )
        .unwrap();
        assert!(read(&path).unwrap().combine_consecutive);
    }

    #[test]
    fn missing_activate_is_an_error() {
        let dir = std::env::temp_dir().join("anm_test_missing");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("autoreduction.cfg");
        fs::write(&path, "ipts: IPTS-1\n").unwrap();
        assert!(read(&path).is_err());
        assert!(set_activate(&path, true).is_err());
    }
}
