//! Content-addressed storage, dual OS file locking, worker leases, sealed
//! protected-path anti-tamper manifests, and unified diff extraction (git temp
//! index + `--no-git` pure-Rust Myers diff).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::chain::{append_to_chain, verify_chain, ChainStatus};
use crate::load_ledger;
use crate::model::{validate_parent_links, LedgerRecord};

/// Internal directories always skipped when expanding protected paths or workspace snapshots.
const ALWAYS_IGNORED_DIRS: [&str; 3] = [".git", "target", ".dream-rsi"];

/// Empty Git tree hash used when diffing a repository with an unborn `HEAD`.
const GIT_EMPTY_TREE_SHA1: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

/// Maximum Myers edit distance before falling back to a full replace hunk to bound memory.
const MAX_MYERS_EDIT_DISTANCE: usize = 4096;

/// Unified diff context lines before and after each changed hunk.
const UNIFIED_DIFF_CONTEXT: usize = 3;

/// Process-local monotonic counter for collision-free temporary file names.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Active in-flight worker lease persisted in `<state_dir>/leases.json`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerLease {
    pub lease_token: String,
    pub worker_pid: u32,
    pub slot: usize,
    #[serde(default)]
    pub signature: Option<String>,
    #[serde(default)]
    pub patch_sha256: Option<String>,
    pub expires_at_unix: u64,
    #[serde(default)]
    pub committed_candidate_id: Option<String>,
}

/// Cryptographic SHA-256 manifest of sealed protected paths.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProtectedManifest {
    pub files: BTreeMap<String, String>,
}

/// RAII guard that releases an exclusive OS file lock on drop.
struct FileLockGuard {
    file: File,
}

impl Drop for FileLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// RAII guard that removes a temporary file on drop.
struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Return the resolved Git common directory for `workspace` if it resides in a Git repository.
pub fn git_common_dir(workspace: &Path) -> Option<PathBuf> {
    let output = git_command(workspace)
        .args(["rev-parse", "--git-common-dir"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let raw = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if raw.is_empty() {
        return None;
    }
    let parsed = PathBuf::from(raw);
    if parsed.is_absolute() {
        Some(parsed)
    } else {
        Some(workspace.join(parsed))
    }
}

/// Return `true` when `workspace` is inside a Git repository.
pub fn is_git_repo(workspace: &Path) -> bool {
    git_common_dir(workspace).is_some()
}

/// Resolve the Dream-RSI state directory for `workspace`.
///
/// When `no_git` is `false` and `workspace` is a Git repository, stores state out
/// of the working tree under `<git-common-dir>/dream-rsi`; otherwise returns
/// `<workspace>/.dream-rsi`.
pub fn resolve_state_dir(workspace: &Path, no_git: bool) -> Result<PathBuf> {
    if !no_git {
        if let Some(common_dir) = git_common_dir(workspace) {
            return Ok(common_dir.join("dream-rsi"));
        }
    }
    Ok(workspace.join(".dream-rsi"))
}

/// Execute `f` while holding an exclusive OS lock on `<state_dir>/ledger.lock`.
pub fn with_ledger_lock<T, F: FnOnce() -> Result<T>>(state_dir: &Path, f: F) -> Result<T> {
    with_file_lock(&state_dir.join("ledger.lock"), f)
}

/// Execute `f` while holding an exclusive OS lock on `<state_dir>/bench.lock`
/// to serialize hardware benchmark timing windows across concurrent workers.
pub fn with_bench_lock<T, F: FnOnce() -> Result<T>>(state_dir: &Path, f: F) -> Result<T> {
    with_file_lock(&state_dir.join("bench.lock"), f)
}

/// Append one validated, hash-chained `LedgerRecord` to `ledger_path` under an
/// exclusive file lock, writing the serialized JSONL line in a single `write_all`
/// plus `sync_data`.
pub fn append_record_locked(
    ledger_path: &Path,
    state_dir: Option<&Path>,
    record: &mut LedgerRecord,
) -> Result<Vec<LedgerRecord>> {
    let lock_path = match state_dir {
        Some(dir) => dir.join("ledger.lock"),
        None => sibling_lock_path(ledger_path),
    };

    with_file_lock(&lock_path, || {
        record.validate().context("validate incoming record")?;

        if let Some(parent) = ledger_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("create ledger parent dir {}", parent.display()))?;
            }
        }

        let mut records = if ledger_path.exists() {
            load_ledger(ledger_path)?
        } else {
            Vec::new()
        };

        let chain = verify_chain(&records);
        if !records.is_empty() && chain.status != ChainStatus::Valid {
            bail!(
                "append requires a valid hash-chained ledger; current status={:?}",
                chain.status
            );
        }

        if records
            .iter()
            .any(|existing| existing.candidate_id == record.candidate_id)
        {
            bail!("candidate `{}` already exists", record.candidate_id);
        }

        let mut staged = record.clone();
        append_to_chain(&mut staged, &records)?;
        records.push(staged.clone());
        validate_parent_links(&records).context("validate parent links after append")?;

        let mut buf = serde_json::to_vec(&staged).context("serialize ledger record")?;
        buf.push(b'\n');

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(ledger_path)
            .with_context(|| format!("open ledger for append {}", ledger_path.display()))?;
        file.write_all(&buf)
            .with_context(|| format!("append record to {}", ledger_path.display()))?;
        file.sync_data()
            .with_context(|| format!("sync ledger {}", ledger_path.display()))?;

        *record = staged;
        Ok(records)
    })
}

/// Store `bytes` in the content-addressed store at
/// `<state_dir>/objects/sha256/<2-hex>/<62-hex>.<ext>` via lock-free write-to-temp
/// and atomic rename.
pub fn put_cas_object(state_dir: &Path, ext: &str, bytes: &[u8]) -> Result<(String, PathBuf)> {
    let clean_ext = sanitize_extension(ext)?;
    let hex = sha256_hex(bytes);
    let target = cas_object_path(state_dir, &hex, clean_ext);

    if target.exists() {
        return Ok((hex, target));
    }

    let parent = target
        .parent()
        .context("CAS object path missing parent directory")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("create CAS directory {}", parent.display()))?;

    let tmp_path = parent.join(format!(
        ".tmp-{}-{}-{}.{}",
        &hex[2..],
        std::process::id(),
        next_temp_id(),
        clean_ext
    ));

    let write_res = (|| -> Result<()> {
        let mut tmp_file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)
            .with_context(|| format!("create CAS temp file {}", tmp_path.display()))?;
        tmp_file
            .write_all(bytes)
            .with_context(|| format!("write CAS temp file {}", tmp_path.display()))?;
        tmp_file
            .sync_data()
            .with_context(|| format!("sync CAS temp file {}", tmp_path.display()))?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, &target) {
        let _ = fs::remove_file(&tmp_path);
        if target.exists() {
            return Ok((hex, target));
        }
        return Err(err).with_context(|| format!("rename CAS object to {}", target.display()));
    }

    Ok((hex, target))
}

/// Load a content-addressed object by its 64-char SHA-256 hex digest and extension.
///
/// Returns `Ok(None)` if the object does not exist, and errors if the digest is
/// malformed or on-disk bytes fail integrity verification.
pub fn get_cas_object(state_dir: &Path, sha256_hex_in: &str, ext: &str) -> Result<Option<Vec<u8>>> {
    let clean_ext = sanitize_extension(ext)?;
    let clean_hex = validate_sha256_hex(sha256_hex_in)?;
    let path = cas_object_path(state_dir, &clean_hex, clean_ext);

    match fs::read(&path) {
        Ok(bytes) => {
            let actual = sha256_hex(&bytes);
            if actual != clean_hex {
                bail!(
                    "CAS integrity mismatch at {}: expected {}, got {}",
                    path.display(),
                    clean_hex,
                    actual
                );
            }
            Ok(Some(bytes))
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err).with_context(|| format!("read CAS object {}", path.display())),
    }
}

/// Register or update an in-flight worker lease in `<state_dir>/leases.json`,
/// pruning expired TTLs and dead worker PIDs.
pub fn register_lease(state_dir: &Path, lease: WorkerLease) -> Result<Vec<WorkerLease>> {
    with_file_lock(&state_dir.join("leases.lock"), || {
        let now = current_unix_secs();
        let mut leases = load_leases_unlocked(state_dir)?;
        prune_leases_in_place(&mut leases, now);
        leases.retain(|existing| existing.lease_token != lease.lease_token);
        leases.push(lease);
        write_leases_atomic(state_dir, &leases)?;
        Ok(leases)
    })
}

/// Record that the worker holding `lease_token` committed `candidate_id`.
pub fn mark_lease_committed(
    state_dir: &Path,
    lease_token: &str,
    candidate_id: &str,
) -> Result<Option<WorkerLease>> {
    with_file_lock(&state_dir.join("leases.lock"), || {
        let now = current_unix_secs();
        let mut leases = load_leases_unlocked(state_dir)?;
        let mut updated = None;
        for lease in &mut leases {
            if lease.lease_token == lease_token {
                lease.committed_candidate_id = Some(candidate_id.to_string());
                updated = Some(lease.clone());
                break;
            }
        }
        prune_leases_in_place(&mut leases, now);
        write_leases_atomic(state_dir, &leases)?;
        Ok(updated)
    })
}

/// Remove the lease identified by `lease_token` from `<state_dir>/leases.json`.
pub fn release_lease(state_dir: &Path, lease_token: &str) -> Result<bool> {
    with_file_lock(&state_dir.join("leases.lock"), || {
        let now = current_unix_secs();
        let mut leases = load_leases_unlocked(state_dir)?;
        let before = leases.len();
        leases.retain(|lease| lease.lease_token != lease_token);
        let removed = leases.len() < before;
        prune_leases_in_place(&mut leases, now);
        write_leases_atomic(state_dir, &leases)?;
        Ok(removed)
    })
}

/// Return all active worker leases after pruning expired TTLs and dead uncommitted PIDs.
pub fn list_active_leases(state_dir: &Path) -> Result<Vec<WorkerLease>> {
    with_file_lock(&state_dir.join("leases.lock"), || {
        let now = current_unix_secs();
        let mut leases = load_leases_unlocked(state_dir)?;
        let before = leases.len();
        prune_leases_in_place(&mut leases, now);
        if leases.len() != before {
            write_leases_atomic(state_dir, &leases)?;
        }
        Ok(leases)
    })
}

/// Expand `protected_paths`, hash every file with SHA-256, copy clean backups into
/// `<state_dir>/sealed/<rel_path>` (preserving executable bits on Unix), and write
/// `<state_dir>/sealed_manifest.json`.
pub fn seal_protected_paths(
    workspace: &Path,
    state_dir: &Path,
    protected_paths: &[String],
) -> Result<ProtectedManifest> {
    let expanded = expand_protected_files(workspace, protected_paths, true)?;
    let sealed_root = state_dir.join("sealed");
    if sealed_root.exists() {
        make_tree_writable(&sealed_root)?;
        fs::remove_dir_all(&sealed_root)
            .with_context(|| format!("clean old sealed dir {}", sealed_root.display()))?;
    }
    fs::create_dir_all(&sealed_root)
        .with_context(|| format!("create sealed dir {}", sealed_root.display()))?;

    let mut manifest = ProtectedManifest::default();
    for (rel_path, src_path) in expanded {
        let bytes = fs::read(&src_path)
            .with_context(|| format!("read protected file {}", src_path.display()))?;
        let digest = sha256_hex(&bytes);
        let dst_path = sealed_root.join(&rel_path);
        if let Some(parent) = dst_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create sealed parent {}", parent.display()))?;
        }
        fs::write(&dst_path, &bytes)
            .with_context(|| format!("write sealed copy {}", dst_path.display()))?;
        copy_permissions_preserving_exec(&src_path, &dst_path, true)?;
        manifest.files.insert(rel_path, digest);
    }

    let manifest_bytes =
        serde_json::to_vec_pretty(&manifest).context("serialize sealed_manifest.json")?;
    write_atomic_file(&state_dir.join("sealed_manifest.json"), &manifest_bytes)?;
    Ok(manifest)
}

/// Verify every file recorded in `<state_dir>/sealed_manifest.json` against `workspace`.
///
/// Returns the sorted list of tampered or missing relative paths (empty means clean).
pub fn verify_protected_paths(workspace: &Path, state_dir: &Path) -> Result<Vec<String>> {
    let manifest_path = state_dir.join("sealed_manifest.json");
    let raw = fs::read(&manifest_path)
        .with_context(|| format!("read sealed manifest {}", manifest_path.display()))?;
    let manifest: ProtectedManifest = serde_json::from_slice(&raw)
        .with_context(|| format!("parse sealed manifest {}", manifest_path.display()))?;

    let mut tampered = Vec::new();
    for (rel_path, expected_hash) in &manifest.files {
        let clean_rel = sanitize_relative_path(rel_path)?;
        let candidate_path = workspace.join(&clean_rel);
        match fs::metadata(&candidate_path) {
            Ok(meta) if meta.is_file() => match fs::read(&candidate_path) {
                Ok(bytes) if sha256_hex(&bytes) == *expected_hash => {}
                _ => tampered.push(rel_path.clone()),
            },
            _ => tampered.push(rel_path.clone()),
        }
    }
    Ok(tampered)
}

/// Restore clean copies of `tampered` relative paths from `<state_dir>/sealed/` back
/// into `workspace`, preserving executable permissions on Unix.
pub fn restore_protected_paths(
    workspace: &Path,
    state_dir: &Path,
    tampered: &[String],
) -> Result<()> {
    let sealed_root = state_dir.join("sealed");
    for rel_path in tampered {
        let clean_rel = sanitize_relative_path(rel_path)?;
        let src_path = sealed_root.join(&clean_rel);
        if !src_path.is_file() {
            bail!(
                "sealed backup missing for `{rel_path}` at {}",
                src_path.display()
            );
        }
        let dst_path = workspace.join(&clean_rel);
        if let Some(parent) = dst_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create parent dir {}", parent.display()))?;
        }
        if dst_path.is_dir() {
            make_tree_writable(&dst_path)?;
            fs::remove_dir_all(&dst_path)
                .with_context(|| format!("remove tampered dir {}", dst_path.display()))?;
        } else if dst_path.exists() {
            set_file_readonly_flag(&dst_path, false)?;
        }
        let bytes = fs::read(&src_path)
            .with_context(|| format!("read sealed backup {}", src_path.display()))?;
        fs::write(&dst_path, &bytes)
            .with_context(|| format!("restore protected file {}", dst_path.display()))?;
        copy_permissions_preserving_exec(&src_path, &dst_path, false)?;
    }
    Ok(())
}

/// Toggle filesystem read-only mode on all files under `protected_paths` as a
/// scratch-worktree accidental-edit speedbump.
pub fn set_protected_readonly(
    workspace: &Path,
    protected_paths: &[String],
    readonly: bool,
) -> Result<()> {
    let expanded = expand_protected_files(workspace, protected_paths, readonly)?;
    for (_, path) in expanded {
        set_file_readonly_flag(&path, readonly)?;
    }
    Ok(())
}

/// Capture a complete unified Git diff (including untracked files) against `base_rev`
/// (defaulting to `HEAD`) using an isolated temporary `GIT_INDEX_FILE` so the
/// workspace's real `.git/index` is never mutated.
///
/// The temporary index is rebuilt with `git read-tree <rev>` instead of copying the
/// real index: a copied index carries stat-cache entries, and a same-size edit made
/// within the filesystem timestamp granularity of checkout (e.g. `param = 1` ->
/// `param = 9`) then looks unchanged to `git add -A`, yielding an intermittently
/// empty patch (racy-clean stat trust; copying also refreshes the index mtime and
/// defeats git's own racy-entry smudging). `read-tree` entries have no stat data,
/// so `add -A` always compares file contents against the base tree.
pub fn capture_git_diff(workspace: &Path, base_rev: Option<&str>) -> Result<String> {
    // Validate that `workspace` is inside a git repository (also resolves worktrees).
    let _real_index = git_index_path(workspace)?;
    let tmp_index = std::env::temp_dir().join(format!(
        "dream-rsi-idx-{}-{}.index",
        std::process::id(),
        next_temp_id()
    ));
    let _guard = TempFileGuard {
        path: tmp_index.clone(),
    };

    let rev = match base_rev {
        Some(explicit) => explicit.to_string(),
        None => {
            if git_rev_exists(workspace, "HEAD") {
                "HEAD".to_string()
            } else {
                GIT_EMPTY_TREE_SHA1.to_string()
            }
        }
    };

    let read_tree_out = git_command(workspace)
        .env("GIT_INDEX_FILE", &tmp_index)
        .args(["read-tree", &rev])
        .output()
        .context("run git read-tree against temporary index")?;
    if !read_tree_out.status.success() {
        bail!(
            "git read-tree {rev} failed: {}",
            String::from_utf8_lossy(&read_tree_out.stderr).trim()
        );
    }

    let add_out = git_command(workspace)
        .env("GIT_INDEX_FILE", &tmp_index)
        .args(["add", "-A"])
        .output()
        .context("run git add -A against temporary index")?;
    if !add_out.status.success() {
        bail!(
            "git add -A failed: {}",
            String::from_utf8_lossy(&add_out.stderr).trim()
        );
    }

    let diff_out = git_command(workspace)
        .env("GIT_INDEX_FILE", &tmp_index)
        .args(["diff", "--cached", "--no-ext-diff", "--no-color", &rev])
        .output()
        .context("run git diff --cached against temporary index")?;
    if !diff_out.status.success() {
        bail!(
            "git diff --cached {rev} failed: {}",
            String::from_utf8_lossy(&diff_out.stderr).trim()
        );
    }

    Ok(String::from_utf8_lossy(&diff_out.stdout).into_owned())
}

/// Compute a pure-Rust Myers unified diff between `old_text` and `new_text` with
/// standard `--- a/<path>` / `+++ b/<path>` headers and 3 lines of context.
pub fn unified_diff_text(path_label: &str, old_text: &str, new_text: &str) -> String {
    if old_text == new_text {
        return String::new();
    }
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();
    if old_lines == new_lines {
        return String::new();
    }

    let ops = myers_diff_ops(&old_lines, &new_lines);
    let change_positions: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter_map(|(idx, op)| (!matches!(op, DiffOp::Equal(_, _))).then_some(idx))
        .collect();
    if change_positions.is_empty() {
        return String::new();
    }

    // Group changes into hunks, merging when separated by <= 2 * CONTEXT equal lines.
    let mut hunks: Vec<(usize, usize)> = Vec::new();
    let mut cur_start = change_positions[0].saturating_sub(UNIFIED_DIFF_CONTEXT);
    let mut cur_end = (change_positions[0] + UNIFIED_DIFF_CONTEXT + 1).min(ops.len());
    for &pos in &change_positions[1..] {
        let next_start = pos.saturating_sub(UNIFIED_DIFF_CONTEXT);
        let next_end = (pos + UNIFIED_DIFF_CONTEXT + 1).min(ops.len());
        if next_start <= cur_end {
            cur_end = next_end;
        } else {
            hunks.push((cur_start, cur_end));
            cur_start = next_start;
            cur_end = next_end;
        }
    }
    hunks.push((cur_start, cur_end));

    let mut out = String::new();
    out.push_str(&format!("--- a/{path_label}\n+++ b/{path_label}\n"));
    for (start, end) in hunks {
        let slice = &ops[start..end];
        let mut old_count = 0usize;
        let mut new_count = 0usize;
        let mut first_old = None;
        let mut first_new = None;
        for op in slice {
            match *op {
                DiffOp::Equal(oi, ni) => {
                    first_old.get_or_insert(oi);
                    first_new.get_or_insert(ni);
                    old_count += 1;
                    new_count += 1;
                }
                DiffOp::Delete(oi) => {
                    first_old.get_or_insert(oi);
                    old_count += 1;
                }
                DiffOp::Insert(ni) => {
                    first_new.get_or_insert(ni);
                    new_count += 1;
                }
            }
        }
        let old_start = if old_count == 0 {
            0
        } else {
            first_old.unwrap_or(0) + 1
        };
        let new_start = if new_count == 0 {
            0
        } else {
            first_new.unwrap_or(0) + 1
        };
        out.push_str(&format!(
            "@@ -{old_start},{old_count} +{new_start},{new_count} @@\n"
        ));
        for op in slice {
            match *op {
                DiffOp::Equal(oi, _) => {
                    out.push(' ');
                    out.push_str(old_lines[oi]);
                    out.push('\n');
                }
                DiffOp::Delete(oi) => {
                    out.push('-');
                    out.push_str(old_lines[oi]);
                    out.push('\n');
                }
                DiffOp::Insert(ni) => {
                    out.push('+');
                    out.push_str(new_lines[ni]);
                    out.push('\n');
                }
            }
        }
    }
    out
}

/// Snapshot non-ignored workspace files into `dest_dir` for `--no-git` operation,
/// returning a deterministic map of relative Unix path -> SHA-256 hex digest.
pub fn snapshot_workspace(
    workspace: &Path,
    dest_dir: &Path,
    ignore_globs: &[String],
) -> Result<BTreeMap<String, String>> {
    let ws_canon = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    if dest_dir.exists() {
        let dest_canon = fs::canonicalize(dest_dir).unwrap_or_else(|_| dest_dir.to_path_buf());
        if dest_canon == ws_canon {
            bail!("snapshot destination must differ from workspace root");
        }
        make_tree_writable(dest_dir)?;
        fs::remove_dir_all(dest_dir)
            .with_context(|| format!("clean existing snapshot {}", dest_dir.display()))?;
    }
    fs::create_dir_all(dest_dir)
        .with_context(|| format!("create snapshot dir {}", dest_dir.display()))?;

    let dest_canon = fs::canonicalize(dest_dir).unwrap_or_else(|_| dest_dir.to_path_buf());
    let files = collect_workspace_files(workspace, ignore_globs, Some(&dest_canon))?;

    let mut hashes = BTreeMap::new();
    for (rel_path, src_path) in files {
        let bytes = fs::read(&src_path)
            .with_context(|| format!("read workspace file {}", src_path.display()))?;
        let digest = sha256_hex(&bytes);
        let dst_path = dest_dir.join(&rel_path);
        if let Some(parent) = dst_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create snapshot parent {}", parent.display()))?;
        }
        fs::write(&dst_path, &bytes)
            .with_context(|| format!("write snapshot file {}", dst_path.display()))?;
        hashes.insert(rel_path, digest);
    }
    Ok(hashes)
}

/// Produce a unified diff comparing `workspace` against a previously captured
/// `--no-git` `snapshot_dir`.
pub fn diff_against_snapshot(
    workspace: &Path,
    snapshot_dir: &Path,
    ignore_globs: &[String],
) -> Result<String> {
    let snap_canon = fs::canonicalize(snapshot_dir).ok();
    let old_files = if snapshot_dir.exists() {
        collect_workspace_files(snapshot_dir, ignore_globs, None)?
    } else {
        BTreeMap::new()
    };
    let new_files = collect_workspace_files(workspace, ignore_globs, snap_canon.as_deref())?;

    let mut all_paths = BTreeSet::new();
    all_paths.extend(old_files.keys().cloned());
    all_paths.extend(new_files.keys().cloned());

    let mut combined = String::new();
    for rel_path in all_paths {
        let old_bytes = match old_files.get(&rel_path) {
            Some(path) => Some(
                fs::read(path).with_context(|| format!("read snapshot file {}", path.display()))?,
            ),
            None => None,
        };
        let new_bytes = match new_files.get(&rel_path) {
            Some(path) => Some(
                fs::read(path)
                    .with_context(|| format!("read workspace file {}", path.display()))?,
            ),
            None => None,
        };
        if old_bytes == new_bytes {
            continue;
        }
        let old_slice = old_bytes.as_deref().unwrap_or(&[]);
        let new_slice = new_bytes.as_deref().unwrap_or(&[]);

        let old_text = std::str::from_utf8(old_slice).ok();
        let new_text = std::str::from_utf8(new_slice).ok();
        let is_binary = old_slice.contains(&0)
            || new_slice.contains(&0)
            || old_text.is_none()
            || new_text.is_none();

        if is_binary {
            combined.push_str(&format!(
                "diff --git a/{rel_path} b/{rel_path}\nBinary files a/{rel_path} and b/{rel_path} differ\n"
            ));
            continue;
        }

        let patch = unified_diff_text(&rel_path, old_text.unwrap_or(""), new_text.unwrap_or(""));
        if !patch.is_empty() {
            combined.push_str(&format!("diff --git a/{rel_path} b/{rel_path}\n"));
            combined.push_str(&patch);
        }
    }
    Ok(combined)
}

/// Acquire an exclusive OS lock on `lock_path`, execute `f`, and always unlock on exit.
fn with_file_lock<T, F: FnOnce() -> Result<T>>(lock_path: &Path, f: F) -> Result<T> {
    if let Some(parent) = lock_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create lock parent dir {}", parent.display()))?;
        }
    }
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(lock_path)
        .with_context(|| format!("open lock file {}", lock_path.display()))?;
    loop {
        match file.lock() {
            Ok(()) => break,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("acquire lock on {}", lock_path.display()));
            }
        }
    }
    let _guard = FileLockGuard { file };
    f()
}

/// Build `<ledger_path>.lock` without stripping existing multi-dot extensions.
fn sibling_lock_path(ledger_path: &Path) -> PathBuf {
    let mut os: OsString = ledger_path.as_os_str().to_os_string();
    os.push(".lock");
    PathBuf::from(os)
}

/// Create a `git -C <workspace>` command stripped of inherited index/gitdir overrides.
fn git_command(workspace: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(workspace)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_ALTERNATE_OBJECT_DIRECTORIES")
        .env_remove("GIT_CEILING_DIRECTORIES")
        // Deterministic internal git behavior: user global/system config
        // (diff.external, color, autocrlf, hooksPath, fsmonitor, ...) must not
        // change patch capture or worktree handling across machines/tests.
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env(
            "GIT_CONFIG_GLOBAL",
            if cfg!(windows) { "NUL" } else { "/dev/null" },
        )
        .stdin(Stdio::null());
    cmd
}

/// Resolve the active Git index file path for `workspace` (handles worktrees and standard repos).
fn git_index_path(workspace: &Path) -> Result<PathBuf> {
    let output = git_command(workspace)
        .args(["rev-parse", "--git-path", "index"])
        .output()
        .context("locate git index via rev-parse --git-path index")?;
    if !output.status.success() {
        bail!(
            "not a git repository (rev-parse --git-path index failed): {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let raw = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let parsed = PathBuf::from(raw);
    Ok(if parsed.is_absolute() {
        parsed
    } else {
        workspace.join(parsed)
    })
}

/// Return `true` if `rev` resolves to a valid object in `workspace`.
fn git_rev_exists(workspace: &Path, rev: &str) -> bool {
    git_command(workspace)
        .args(["rev-parse", "--verify", "--quiet", rev])
        .output()
        .is_ok_and(|out| out.status.success())
}

/// Compute lowercase 64-char SHA-256 hex digest of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Return the next process-unique numeric suffix for temp filenames.
fn next_temp_id() -> u64 {
    TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
}

/// Validate and normalize a CAS object file extension.
fn sanitize_extension(ext: &str) -> Result<&str> {
    let clean = ext.trim().trim_start_matches('.');
    if clean.is_empty()
        || clean.contains('/')
        || clean.contains('\\')
        || clean.contains("..")
        || !clean
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.')
    {
        bail!("invalid CAS object extension `{ext}`");
    }
    Ok(clean)
}

/// Validate that `hex` is a 64-character hexadecimal SHA-256 string and lowercase it.
fn validate_sha256_hex(hex: &str) -> Result<String> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid sha256 hex digest `{hex}`");
    }
    Ok(trimmed.to_ascii_lowercase())
}

/// Compute the sharded CAS path `<state_dir>/objects/sha256/<2-hex>/<62-hex>.<ext>`.
fn cas_object_path(state_dir: &Path, sha256_hex: &str, ext: &str) -> PathBuf {
    state_dir
        .join("objects")
        .join("sha256")
        .join(&sha256_hex[..2])
        .join(format!("{}.{ext}", &sha256_hex[2..]))
}

/// Return current UNIX timestamp in seconds.
fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Load `<state_dir>/leases.json`, returning an empty list if absent.
fn load_leases_unlocked(state_dir: &Path) -> Result<Vec<WorkerLease>> {
    let path = state_dir.join("leases.json");
    match fs::read(&path) {
        Ok(bytes) => {
            if bytes.iter().all(u8::is_ascii_whitespace) {
                return Ok(Vec::new());
            }
            serde_json::from_slice(&bytes)
                .with_context(|| format!("parse leases table {}", path.display()))
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(Vec::new()),
        Err(err) => Err(err).with_context(|| format!("read leases table {}", path.display())),
    }
}

/// Atomically persist `leases` to `<state_dir>/leases.json`.
fn write_leases_atomic(state_dir: &Path, leases: &[WorkerLease]) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(leases).context("serialize leases.json")?;
    write_atomic_file(&state_dir.join("leases.json"), &bytes)
}

/// Prune expired leases and uncommitted leases whose worker PID is no longer alive.
fn prune_leases_in_place(leases: &mut Vec<WorkerLease>, now_unix: u64) {
    leases.retain(|lease| {
        if lease.expires_at_unix <= now_unix {
            return false;
        }
        if lease.committed_candidate_id.is_some() {
            return true;
        }
        is_pid_alive(lease.worker_pid)
    });
}

/// Check whether `pid` is alive using `kill -0 <pid>` on Unix without depending on `libc`.
fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 || pid > i32::MAX as u32 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }
    #[cfg(unix)]
    {
        match Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
        {
            Ok(out) if out.status.success() => true,
            Ok(out) => {
                let stderr = String::from_utf8_lossy(&out.stderr).to_ascii_lowercase();
                stderr.contains("not permitted") || stderr.contains("eperm")
            }
            Err(_) => false,
        }
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Atomically write `bytes` to `target` via a sibling temporary file and rename.
fn write_atomic_file(target: &Path, bytes: &[u8]) -> Result<()> {
    let parent = target
        .parent()
        .context("atomic write target missing parent directory")?;
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create parent dir {}", parent.display()))?;
    }
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let tmp_path = parent.join(format!(
        ".{file_name}.tmp-{}-{}",
        std::process::id(),
        next_temp_id()
    ));
    let write_res = (|| -> Result<()> {
        let mut tmp_file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)
            .with_context(|| format!("create temp file {}", tmp_path.display()))?;
        tmp_file
            .write_all(bytes)
            .with_context(|| format!("write temp file {}", tmp_path.display()))?;
        tmp_file
            .sync_data()
            .with_context(|| format!("sync temp file {}", tmp_path.display()))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| format!("rename temp file to {}", target.display()));
    }
    Ok(())
}

/// Validate a relative path contains no root prefix or parent traversal (`..`),
/// returning a normalized forward-slash relative string.
fn sanitize_relative_path(raw: &str) -> Result<String> {
    let mut parts = Vec::new();
    for component in Path::new(raw).components() {
        match component {
            Component::CurDir => {}
            Component::Normal(seg) => {
                let text = seg
                    .to_str()
                    .with_context(|| format!("non-UTF-8 path component in `{raw}`"))?;
                parts.push(text.to_string());
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("protected path `{raw}` must be relative inside workspace");
            }
        }
    }
    if parts.is_empty() {
        bail!("protected path `{raw}` cannot be empty");
    }
    Ok(parts.join("/"))
}

/// Expand configured `protected_paths` into a sorted map of `rel_path -> full_path`,
/// ignoring `.git`, `target`, and `.dream-rsi`.
fn expand_protected_files(
    workspace: &Path,
    protected_paths: &[String],
    require_exists: bool,
) -> Result<BTreeMap<String, PathBuf>> {
    let mut files = BTreeMap::new();
    for raw in protected_paths {
        let rel = sanitize_relative_path(raw)?;
        let full = workspace.join(&rel);
        if !full.exists() {
            if require_exists {
                bail!(
                    "protected path `{raw}` does not exist at {}",
                    full.display()
                );
            }
            continue;
        }
        let meta = fs::symlink_metadata(&full)
            .with_context(|| format!("stat protected path {}", full.display()))?;
        if meta.is_dir() {
            walk_protected_dir(&full, &rel, &mut files)?;
        } else if meta.is_file() {
            files.insert(rel, full);
        } else if meta.file_type().is_symlink() {
            let target_meta = fs::metadata(&full)
                .with_context(|| format!("stat symlink target {}", full.display()))?;
            if target_meta.is_file() {
                files.insert(rel, full);
            } else if target_meta.is_dir() {
                walk_protected_dir(&full, &rel, &mut files)?;
            }
        }
    }
    Ok(files)
}

/// Recursively collect regular files under a protected directory, skipping ignored dirs.
fn walk_protected_dir(
    dir: &Path,
    rel_prefix: &str,
    out: &mut BTreeMap<String, PathBuf>,
) -> Result<()> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read dir {}", dir.display()))? {
        entries.push(entry.with_context(|| format!("read dir entry in {}", dir.display()))?);
    }
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if ALWAYS_IGNORED_DIRS.contains(&name_str) {
            continue;
        }
        let path = entry.path();
        let file_type = entry
            .file_type()
            .with_context(|| format!("read file type {}", path.display()))?;
        let rel = format!("{rel_prefix}/{name_str}");
        if file_type.is_dir() {
            walk_protected_dir(&path, &rel, out)?;
        } else if file_type.is_file() {
            out.insert(rel, path);
        }
    }
    Ok(())
}

/// Copy file permissions from `src` to `dst`, preserving executable bits on Unix.
///
/// When `ensure_owner_rw` is `true` (sealed backups), ensures owner read/write bits
/// are set so future re-sealing can clean the sealed copy cleanly.
fn copy_permissions_preserving_exec(src: &Path, dst: &Path, ensure_owner_rw: bool) -> Result<()> {
    let src_perms = fs::metadata(src)
        .with_context(|| format!("read permissions of {}", src.display()))?
        .permissions();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut mode = src_perms.mode() & 0o777;
        if ensure_owner_rw {
            mode |= 0o600;
        }
        fs::set_permissions(dst, fs::Permissions::from_mode(mode))
            .with_context(|| format!("set permissions on {}", dst.display()))?;
    }
    #[cfg(not(unix))]
    {
        let mut perms = src_perms;
        if ensure_owner_rw {
            perms.set_readonly(false);
        }
        fs::set_permissions(dst, perms)
            .with_context(|| format!("set permissions on {}", dst.display()))?;
    }
    Ok(())
}

/// Toggle read-only mode on one file while preserving executable bits on Unix.
fn set_file_readonly_flag(path: &Path, readonly: bool) -> Result<()> {
    let meta = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let current = meta.permissions().mode() & 0o777;
        let next = if readonly {
            current & !0o222
        } else {
            current | 0o200
        };
        fs::set_permissions(path, fs::Permissions::from_mode(next))
            .with_context(|| format!("chmod {} -> {next:o}", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        let mut perms = meta.permissions();
        perms.set_readonly(readonly);
        fs::set_permissions(path, perms)
            .with_context(|| format!("set readonly={readonly} on {}", path.display()))?;
    }
    Ok(())
}

/// Recursively restore owner write permissions so cleanup of read-only copies succeeds.
fn make_tree_writable(root: &Path) -> Result<()> {
    let meta = match fs::symlink_metadata(root) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err).with_context(|| format!("stat {}", root.display())),
    };
    if meta.file_type().is_symlink() {
        return Ok(());
    }
    if meta.is_dir() {
        set_file_readonly_flag(root, false)?;
        for entry in fs::read_dir(root).with_context(|| format!("read dir {}", root.display()))? {
            let entry = entry?;
            make_tree_writable(&entry.path())?;
        }
    } else if meta.is_file() {
        set_file_readonly_flag(root, false)?;
    }
    Ok(())
}

/// Collect regular workspace files as `rel_unix_path -> full_path`, honoring default
/// ignores, `ignore_globs`, and an optional canonicalized path to skip (e.g. snapshot dir).
fn collect_workspace_files(
    root: &Path,
    ignore_globs: &[String],
    skip_dir_canon: Option<&Path>,
) -> Result<BTreeMap<String, PathBuf>> {
    let mut out = BTreeMap::new();
    walk_workspace_dir(root, "", ignore_globs, skip_dir_canon, &mut out)?;
    Ok(out)
}

/// Recursive directory walker backing `snapshot_workspace` and `diff_against_snapshot`.
fn walk_workspace_dir(
    dir: &Path,
    rel_prefix: &str,
    ignore_globs: &[String],
    skip_dir_canon: Option<&Path>,
    out: &mut BTreeMap<String, PathBuf>,
) -> Result<()> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read dir {}", dir.display()))? {
        entries.push(entry.with_context(|| format!("read dir entry in {}", dir.display()))?);
    }
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let path = entry.path();
        let file_type = entry
            .file_type()
            .with_context(|| format!("read file type {}", path.display()))?;
        if file_type.is_symlink() {
            continue;
        }
        let rel = if rel_prefix.is_empty() {
            name_str.to_string()
        } else {
            format!("{rel_prefix}/{name_str}")
        };

        if file_type.is_dir() {
            if ALWAYS_IGNORED_DIRS.contains(&name_str) {
                continue;
            }
            if let Some(skip) = skip_dir_canon {
                if fs::canonicalize(&path).is_ok_and(|canon| canon == skip) {
                    continue;
                }
            }
            if is_ignored_path(&rel, true, ignore_globs) {
                continue;
            }
            walk_workspace_dir(&path, &rel, ignore_globs, skip_dir_canon, out)?;
        } else if file_type.is_file() {
            if is_ignored_path(&rel, false, ignore_globs) {
                continue;
            }
            out.insert(rel, path);
        }
    }
    Ok(())
}

/// Return `true` when `rel_path` matches any glob pattern in `ignore_globs`.
fn is_ignored_path(rel_path: &str, is_dir: bool, ignore_globs: &[String]) -> bool {
    for raw_pat in ignore_globs {
        let trimmed = raw_pat.trim();
        if trimmed.is_empty() {
            continue;
        }
        let dir_only = trimmed.ends_with('/');
        let pat = trimmed.trim_start_matches("./").trim_end_matches('/');
        if pat.is_empty() {
            continue;
        }
        if dir_only && !is_dir {
            // Also match files nested inside a directory matching `pat/`.
            if rel_path
                .split('/')
                .take(rel_path.split('/').count().saturating_sub(1))
                .any(|seg| wildcard_match(pat, seg, false))
            {
                return true;
            }
            if rel_path.starts_with(&format!("{pat}/")) {
                return true;
            }
            continue;
        }
        if !pat.contains('/') {
            if rel_path
                .split('/')
                .any(|seg| wildcard_match(pat, seg, false))
            {
                return true;
            }
        } else if wildcard_match(pat, rel_path, true) {
            return true;
        }
    }
    false
}

/// Simple glob matcher supporting `*`, `**` (when `allow_slash`), and `?`.
fn wildcard_match(pattern: &str, text: &str, allow_double_star: bool) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (pn, tn) = (p.len(), t.len());
    let mut dp = vec![vec![false; tn + 1]; pn + 1];
    dp[0][0] = true;

    for i in 1..=pn {
        let is_double_star = allow_double_star && p[i - 1] == '*' && i >= 2 && p[i - 2] == '*';
        if p[i - 1] == '*' {
            dp[i][0] = dp[i - 1][0];
        }
        for j in 1..=tn {
            if p[i - 1] == '*' {
                if is_double_star {
                    dp[i][j] = dp[i - 1][j] || dp[i][j - 1];
                } else {
                    dp[i][j] = dp[i - 1][j] || (t[j - 1] != '/' && dp[i][j - 1]);
                }
            } else if p[i - 1] == '?' {
                dp[i][j] = t[j - 1] != '/' && dp[i - 1][j - 1];
            } else {
                dp[i][j] = p[i - 1] == t[j - 1] && dp[i - 1][j - 1];
            }
        }
    }
    dp[pn][tn]
}

/// Line-level edit operation emitted by the pure-Rust Myers diff routine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiffOp {
    Equal(usize, usize),
    Delete(usize),
    Insert(usize),
}

/// Compute a shortest edit script between `a` and `b` using Myers' O(ND) algorithm
/// with banded `O(d^2)` trace storage and a bounded fallback for huge rewrites.
fn myers_diff_ops(a: &[&str], b: &[&str]) -> Vec<DiffOp> {
    let n = a.len();
    let m = b.len();
    if n == 0 {
        return (0..m).map(DiffOp::Insert).collect();
    }
    if m == 0 {
        return (0..n).map(DiffOp::Delete).collect();
    }

    let max_d = (n + m).min(MAX_MYERS_EDIT_DISTANCE);
    let offset = max_d as isize;
    let mut v = vec![0usize; 2 * max_d + 1];
    let mut trace: Vec<Vec<usize>> = Vec::new();
    let mut found_d = None;

    for d in 0..=max_d {
        let d_i = d as isize;
        let mut step_v = Vec::with_capacity(d + 1);
        let mut k = -d_i;
        while k <= d_i {
            let mut x = if d == 0 {
                0
            } else if k == -d_i
                || (k != d_i && v[(k - 1 + offset) as usize] < v[(k + 1 + offset) as usize])
            {
                v[(k + 1 + offset) as usize]
            } else {
                v[(k - 1 + offset) as usize] + 1
            };
            let mut y = (x as isize - k) as usize;
            while x < n && y < m && a[x] == b[y] {
                x += 1;
                y += 1;
            }
            v[(k + offset) as usize] = x;
            step_v.push(x);
            if x == n && y == m {
                found_d = Some(d);
            }
            k += 2;
        }
        trace.push(step_v);
        if found_d.is_some() {
            break;
        }
    }

    let Some(final_d) = found_d else {
        // Fallback when edit distance exceeds MAX_MYERS_EDIT_DISTANCE: full delete + insert.
        let mut fallback = Vec::with_capacity(n + m);
        fallback.extend((0..n).map(DiffOp::Delete));
        fallback.extend((0..m).map(DiffOp::Insert));
        return fallback;
    };

    let get_v = |step: usize, diag: isize| -> usize {
        let idx = ((diag + step as isize) / 2) as usize;
        trace[step][idx]
    };

    let mut ops = Vec::with_capacity(n + m);
    let mut x = n;
    let mut y = m;
    for d in (1..=final_d).rev() {
        let d_i = d as isize;
        let k = x as isize - y as isize;
        let prev_k = if k == -d_i || (k != d_i && get_v(d - 1, k - 1) < get_v(d - 1, k + 1)) {
            k + 1
        } else {
            k - 1
        };
        let prev_x = get_v(d - 1, prev_k);
        let prev_y = (prev_x as isize - prev_k) as usize;

        while x > prev_x && y > prev_y {
            x -= 1;
            y -= 1;
            ops.push(DiffOp::Equal(x, y));
        }
        if x == prev_x {
            y -= 1;
            ops.push(DiffOp::Insert(y));
        } else {
            x -= 1;
            ops.push(DiffOp::Delete(x));
        }
    }
    while x > 0 && y > 0 {
        x -= 1;
        y -= 1;
        ops.push(DiffOp::Equal(x, y));
    }
    ops.reverse();
    ops
}

/// Apply a single-file unified diff (emitted by `unified_diff_text`) to `old_text` in tests.
#[cfg(test)]
fn apply_unified_diff_for_test(old_text: &str, diff: &str) -> Result<String> {
    if diff.is_empty() {
        return Ok(old_text.to_string());
    }
    let old_lines: Vec<&str> = old_text.lines().collect();
    let mut out_lines: Vec<String> = Vec::new();
    let mut cursor = 0usize;
    let lines: Vec<&str> = diff.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        if line.starts_with("--- ") || line.starts_with("+++ ") {
            i += 1;
            continue;
        }
        if line.starts_with("@@ ") {
            let header = line
                .strip_prefix("@@ -")
                .and_then(|rest| rest.split_once(" +"))
                .context("parse hunk header")?
                .0;
            let (old_start, old_count): (usize, usize) = match header.split_once(',') {
                Some((s, c)) => (s.parse()?, c.parse()?),
                None => (header.parse()?, 1),
            };
            let target_idx = if old_count == 0 {
                old_start
            } else {
                old_start.saturating_sub(1)
            };
            while cursor < target_idx {
                out_lines.push(old_lines[cursor].to_string());
                cursor += 1;
            }
            i += 1;
            while i < lines.len() && !lines[i].starts_with("@@ ") {
                let l = lines[i];
                if let Some(rest) = l.strip_prefix(' ') {
                    assert_eq!(old_lines[cursor], rest, "context mismatch");
                    out_lines.push(rest.to_string());
                    cursor += 1;
                } else if let Some(rest) = l.strip_prefix('-') {
                    assert_eq!(old_lines[cursor], rest, "delete mismatch");
                    cursor += 1;
                } else if let Some(rest) = l.strip_prefix('+') {
                    out_lines.push(rest.to_string());
                }
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    while cursor < old_lines.len() {
        out_lines.push(old_lines[cursor].to_string());
        cursor += 1;
    }
    if out_lines.is_empty() {
        Ok(String::new())
    } else {
        Ok(format!("{}\n", out_lines.join("\n")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};
    use std::thread;

    use tempfile::tempdir;

    use crate::model::current_test_record;

    fn init_temp_git_repo(dir: &Path) {
        let run = |args: &[&str]| {
            let out = Command::new("git")
                .arg("-C")
                .arg(dir)
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_INDEX_FILE")
                .args(args)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };
        run(&["init"]);
        run(&["config", "user.name", "Test User"]);
        run(&["config", "user.email", "test@example.com"]);
    }

    #[test]
    fn resolve_state_dir_handles_git_and_no_git() {
        let tmp = tempdir().unwrap();
        assert!(!is_git_repo(tmp.path()));
        assert_eq!(
            resolve_state_dir(tmp.path(), false).unwrap(),
            tmp.path().join(".dream-rsi")
        );

        init_temp_git_repo(tmp.path());
        assert!(is_git_repo(tmp.path()));
        let git_state = resolve_state_dir(tmp.path(), false).unwrap();
        assert_eq!(
            fs::canonicalize(git_state.parent().unwrap()).unwrap(),
            fs::canonicalize(tmp.path().join(".git")).unwrap()
        );
        assert_eq!(git_state.file_name().unwrap(), "dream-rsi");

        // Explicit --no-git always uses `<workspace>/.dream-rsi`.
        assert_eq!(
            resolve_state_dir(tmp.path(), true).unwrap(),
            tmp.path().join(".dream-rsi")
        );
    }

    #[test]
    fn concurrent_append_record_locked_preserves_valid_hash_chain() {
        let tmp = tempdir().unwrap();
        let state_dir = tmp.path().join("state");
        let ledger_path = state_dir.join("ledger.v2.jsonl");

        let threads = 8usize;
        let per_thread = 3usize;
        let barrier = Arc::new(Barrier::new(threads));

        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let barrier = Arc::clone(&barrier);
            let state_dir = state_dir.clone();
            let ledger_path = ledger_path.clone();
            handles.push(thread::spawn(move || {
                barrier.wait();
                for step in 0..per_thread {
                    let id = format!("cand-t{tid}-s{step}");
                    let mut record = current_test_record(&id, &format!("worker-{tid}-{step}"));
                    record.round = (step as u32) + 1;
                    record.evaluations[0].round = Some(record.round);
                    let updated = append_record_locked(&ledger_path, Some(&state_dir), &mut record)
                        .expect("concurrent locked append must succeed");
                    assert!(record.seq.is_some());
                    assert!(record.prev_hash.is_some());
                    assert!(record.record_hash.is_some());
                    assert!(updated.iter().any(|r| r.candidate_id == id));
                }
            }));
        }

        for handle in handles {
            handle.join().expect("worker thread panicked");
        }

        let loaded = load_ledger(&ledger_path).expect("reload ledger after concurrent appends");
        let total = threads * per_thread;
        assert_eq!(loaded.len(), total);
        let report = verify_chain(&loaded);
        assert_eq!(
            report.status,
            ChainStatus::Valid,
            "chain errors: {:?}",
            report.errors
        );
        let unique_ids: BTreeSet<&str> = loaded.iter().map(|r| r.candidate_id.as_str()).collect();
        assert_eq!(unique_ids.len(), total);

        // Duplicate candidate_id is rejected without corrupting the file.
        let mut dup = current_test_record("cand-t0-s0", "dup");
        assert!(append_record_locked(&ledger_path, Some(&state_dir), &mut dup).is_err());
        let reloaded = load_ledger(&ledger_path).unwrap();
        assert_eq!(reloaded.len(), total);
        assert_eq!(verify_chain(&reloaded).status, ChainStatus::Valid);
    }

    #[test]
    fn bench_lock_serializes_critical_sections() {
        let tmp = tempdir().unwrap();
        let state_dir = tmp.path().join("state");
        let counter_path = state_dir.join("counter.txt");
        fs::create_dir_all(&state_dir).unwrap();
        fs::write(&counter_path, "0").unwrap();

        let barrier = Arc::new(Barrier::new(4));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let barrier = Arc::clone(&barrier);
            let state_dir = state_dir.clone();
            let counter_path = counter_path.clone();
            handles.push(thread::spawn(move || {
                barrier.wait();
                for _ in 0..5 {
                    with_bench_lock(&state_dir, || {
                        let cur: usize = fs::read_to_string(&counter_path)?.trim().parse()?;
                        fs::write(&counter_path, (cur + 1).to_string())?;
                        Ok(())
                    })
                    .unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(fs::read_to_string(&counter_path).unwrap(), "20");
    }

    #[test]
    fn cas_put_and_get_are_idempotent_and_detect_corruption() {
        let tmp = tempdir().unwrap();
        let state_dir = tmp.path().join("state");
        let payload = b"diff --git a/src/lib.rs b/src/lib.rs\n+fn fast() {}\n";

        let (hex1, path1) = put_cas_object(&state_dir, "patch", payload).unwrap();
        let (hex2, path2) = put_cas_object(&state_dir, ".patch", payload).unwrap();
        assert_eq!(hex1, hex2);
        assert_eq!(path1, path2);
        assert!(path1.ends_with(format!(
            "objects/sha256/{}/{}.patch",
            &hex1[..2],
            &hex1[2..]
        )));

        let loaded = get_cas_object(&state_dir, &hex1, "patch").unwrap().unwrap();
        assert_eq!(loaded, payload);
        assert_eq!(
            get_cas_object(&state_dir, &"0".repeat(64), "patch").unwrap(),
            None
        );

        // Corrupt on-disk bytes -> integrity check rejects.
        fs::write(&path1, b"corrupted").unwrap();
        assert!(get_cas_object(&state_dir, &hex1, "patch").is_err());
    }

    #[test]
    fn leases_register_commit_release_and_prune_expired_and_dead_pids() {
        let tmp = tempdir().unwrap();
        let state_dir = tmp.path().join("state");
        let now = current_unix_secs();

        // Active lease on our own live PID.
        let live = WorkerLease {
            lease_token: "tok-live".to_string(),
            worker_pid: std::process::id(),
            slot: 0,
            signature: Some("simd-lut".to_string()),
            patch_sha256: None,
            expires_at_unix: now + 300,
            committed_candidate_id: None,
        };
        register_lease(&state_dir, live).unwrap();

        // Expired lease on live PID should be pruned.
        let expired = WorkerLease {
            lease_token: "tok-expired".to_string(),
            worker_pid: std::process::id(),
            slot: 1,
            signature: None,
            patch_sha256: None,
            expires_at_unix: now.saturating_sub(5),
            committed_candidate_id: None,
        };
        register_lease(&state_dir, expired).unwrap();

        // Uncommitted lease on a guaranteed-dead PID should be pruned on Unix.
        let dead_pid = {
            #[cfg(unix)]
            {
                let mut child = Command::new("true").spawn().unwrap();
                let pid = child.id();
                let _ = child.wait();
                pid
            }
            #[cfg(not(unix))]
            {
                0u32
            }
        };
        let dead = WorkerLease {
            lease_token: "tok-dead".to_string(),
            worker_pid: dead_pid,
            slot: 2,
            signature: None,
            patch_sha256: None,
            expires_at_unix: now + 300,
            committed_candidate_id: None,
        };
        register_lease(&state_dir, dead).unwrap();

        let active = list_active_leases(&state_dir).unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].lease_token, "tok-live");

        // Commit and verify persistence.
        let committed = mark_lease_committed(&state_dir, "tok-live", "cand-42")
            .unwrap()
            .unwrap();
        assert_eq!(committed.committed_candidate_id.as_deref(), Some("cand-42"));

        assert!(release_lease(&state_dir, "tok-live").unwrap());
        assert!(list_active_leases(&state_dir).unwrap().is_empty());
    }

    #[test]
    fn seal_verify_restore_and_readonly_detect_and_repair_tampering() {
        let tmp = tempdir().unwrap();
        let ws = tmp.path().join("ws");
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(ws.join("scripts")).unwrap();
        fs::create_dir_all(ws.join("scripts/target")).unwrap();

        let bench_script = ws.join("scripts/bench.sh");
        let original = "#!/bin/sh\necho 42\n";
        fs::write(&bench_script, original).unwrap();
        // Ignored dir inside protected dir must not be sealed.
        fs::write(ws.join("scripts/target/ignored.bin"), b"ignored").unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&bench_script, fs::Permissions::from_mode(0o755)).unwrap();
        }

        let protected = vec!["scripts".to_string()];
        let manifest = seal_protected_paths(&ws, &state_dir, &protected).unwrap();
        assert_eq!(manifest.files.len(), 1);
        assert!(manifest.files.contains_key("scripts/bench.sh"));
        assert!(verify_protected_paths(&ws, &state_dir).unwrap().is_empty());

        // Speedbump read-only toggle preserves executable bit on Unix.
        set_protected_readonly(&ws, &protected, true).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&bench_script).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                mode & 0o222,
                0,
                "expected write bits cleared, mode={mode:o}"
            );
            assert_ne!(
                mode & 0o111,
                0,
                "expected exec bit preserved, mode={mode:o}"
            );
        }

        // Simulate atomic unlink+replace tamper (bypassing chmod 0o555).
        fs::remove_file(&bench_script).unwrap();
        fs::write(&bench_script, "#!/bin/sh\necho 999999\n").unwrap();

        let tampered = verify_protected_paths(&ws, &state_dir).unwrap();
        assert_eq!(tampered, vec!["scripts/bench.sh".to_string()]);

        // Restore clean sealed copy and verify clean + executable.
        restore_protected_paths(&ws, &state_dir, &tampered).unwrap();
        assert_eq!(fs::read_to_string(&bench_script).unwrap(), original);
        assert!(verify_protected_paths(&ws, &state_dir).unwrap().is_empty());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&bench_script).unwrap().permissions().mode() & 0o777;
            assert_ne!(mode & 0o100, 0, "restored script must remain executable");
        }

        set_protected_readonly(&ws, &protected, false).unwrap();
    }

    #[test]
    fn unified_diff_text_and_snapshot_diff_roundtrip_cleanly() {
        let old_doc = "line1\nline2\nline3\nline4\nline5\nline6\nline7\nline8\nline9\nline10\n";
        let new_doc =
            "line1\nline2_mod\nline3\nline4\nline5\nline6\nline7\nline8\nline9\nline10\nline11\n";

        let diff = unified_diff_text("src/kernel.rs", old_doc, new_doc);
        assert!(diff.starts_with("--- a/src/kernel.rs\n+++ b/src/kernel.rs\n@@ "));
        assert!(diff.contains("-line2\n+line2_mod\n"));
        assert!(diff.contains("+line11\n"));
        // Two separated hunks because lines 3..=9 is 7 unchanged lines (> 2*3 context).
        assert_eq!(diff.matches("\n@@ ").count(), 2, "diff:\n{diff}");
        assert_eq!(
            apply_unified_diff_for_test(old_doc, &diff).unwrap(),
            new_doc
        );

        // Edge cases: empty -> non-empty and non-empty -> empty.
        let add_all = unified_diff_text("new.rs", "", "a\nb\n");
        assert!(add_all.contains("@@ -0,0 +1,2 @@\n"));
        assert_eq!(apply_unified_diff_for_test("", &add_all).unwrap(), "a\nb\n");

        let del_all = unified_diff_text("gone.rs", "a\nb\n", "");
        assert!(del_all.contains("@@ -1,2 +0,0 @@\n"));
        assert_eq!(apply_unified_diff_for_test("a\nb\n", &del_all).unwrap(), "");

        // --no-git snapshot + diff_against_snapshot.
        let tmp = tempdir().unwrap();
        let ws = tmp.path().join("nogit_ws");
        let snap = ws.join(".dream-rsi/snapshots/base");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::create_dir_all(ws.join("build")).unwrap();
        fs::write(ws.join("src/main.rs"), "fn main() {\n    let x = 1;\n}\n").unwrap();
        fs::write(ws.join("build/artifact.o"), b"ignored").unwrap();

        let ignores = vec!["build/".to_string(), "*.tmp".to_string()];
        let snap_hashes = snapshot_workspace(&ws, &snap, &ignores).unwrap();
        assert_eq!(snap_hashes.len(), 1);
        assert!(snap_hashes.contains_key("src/main.rs"));

        // Edit existing file, add a new source file, and add an ignored file.
        fs::write(ws.join("src/main.rs"), "fn main() {\n    let x = 2;\n}\n").unwrap();
        fs::write(ws.join("src/helper.rs"), "pub fn help() -> u32 { 7 }\n").unwrap();
        fs::write(ws.join("src/scratch.tmp"), "ignore me").unwrap();

        let patch = diff_against_snapshot(&ws, &snap, &ignores).unwrap();
        assert!(patch.contains("--- a/src/main.rs\n+++ b/src/main.rs\n"));
        assert!(patch.contains("-    let x = 1;\n+    let x = 2;\n"));
        assert!(patch.contains("--- a/src/helper.rs\n+++ b/src/helper.rs\n"));
        assert!(patch.contains("+pub fn help() -> u32 { 7 }\n"));
        assert!(!patch.contains("scratch.tmp"));
        assert!(!patch.contains("artifact.o"));
    }

    #[test]
    fn capture_git_diff_includes_untracked_without_mutating_real_index() {
        let tmp = tempdir().unwrap();
        init_temp_git_repo(tmp.path());

        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::write(tmp.path().join("src/lib.rs"), "pub fn v() -> i32 { 1 }\n").unwrap();

        let commit = Command::new("git")
            .arg("-C")
            .arg(tmp.path())
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .args(["add", "src/lib.rs"])
            .output()
            .unwrap();
        assert!(commit.status.success());
        let commit = Command::new("git")
            .arg("-C")
            .arg(tmp.path())
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .args(["commit", "-m", "initial"])
            .output()
            .unwrap();
        assert!(commit.status.success());

        // Snapshot exact bytes of `.git/index` before making working-tree changes.
        let index_path = tmp.path().join(".git/index");
        let index_before = fs::read(&index_path).unwrap();

        // Modify tracked file and create a brand-new untracked file.
        fs::write(tmp.path().join("src/lib.rs"), "pub fn v() -> i32 { 2 }\n").unwrap();
        fs::write(
            tmp.path().join("src/new_opt.rs"),
            "pub fn fast() -> i32 { 42 }\n",
        )
        .unwrap();

        let patch = capture_git_diff(tmp.path(), None).unwrap();
        assert!(
            patch.contains("-pub fn v() -> i32 { 1 }"),
            "patch:\n{patch}"
        );
        assert!(
            patch.contains("+pub fn v() -> i32 { 2 }"),
            "patch:\n{patch}"
        );
        assert!(
            patch.contains("b/src/new_opt.rs") && patch.contains("+pub fn fast() -> i32 { 42 }"),
            "untracked file missing from patch:\n{patch}"
        );

        // Real `.git/index` must be byte-for-byte untouched and `new_opt.rs` still untracked!
        let index_after = fs::read(&index_path).unwrap();
        assert_eq!(index_before, index_after);
        let status = Command::new("git")
            .arg("-C")
            .arg(tmp.path())
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .args(["status", "--porcelain"])
            .output()
            .unwrap();
        let porcelain = String::from_utf8_lossy(&status.stdout);
        assert!(
            porcelain.contains("?? src/new_opt.rs"),
            "real index was mutated: {porcelain}"
        );

        // Linked git worktree: resolve_state_dir shares `<main>/.git/dream-rsi`,
        // and capture_git_diff handles `.git` pointer files without touching worktree index.
        let wt_parent = tempdir().unwrap();
        let wt_dir = wt_parent.path().join("wt-test");
        let wt_out = Command::new("git")
            .arg("-C")
            .arg(tmp.path())
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .args(["worktree", "add", "-b", "wt-branch"])
            .arg(&wt_dir)
            .output()
            .unwrap();
        assert!(wt_out.status.success());

        let main_state = resolve_state_dir(tmp.path(), false).unwrap();
        let wt_state = resolve_state_dir(&wt_dir, false).unwrap();
        assert_eq!(
            fs::canonicalize(main_state.parent().unwrap()).unwrap(),
            fs::canonicalize(wt_state.parent().unwrap()).unwrap()
        );
        fs::write(wt_dir.join("src/wt_only.rs"), "pub fn wt() {}\n").unwrap();
        let wt_patch = capture_git_diff(&wt_dir, Some("HEAD")).unwrap();
        assert!(wt_patch.contains("b/src/wt_only.rs"));
        assert!(wt_patch.contains("+pub fn wt() {}"));
    }

    #[test]
    fn sibling_lock_and_parent_validation_reject_invalid_append_without_mutating_file() {
        let tmp = tempdir().unwrap();
        let ledger_path = tmp.path().join("ledger.v2.jsonl");

        let mut root = current_test_record("root", "root");
        root.round = 1;
        root.evaluations[0].round = Some(1);
        append_record_locked(&ledger_path, None, &mut root).unwrap();
        assert!(tmp.path().join("ledger.v2.jsonl.lock").exists());

        // Missing parent must fail without writing to disk or mutating `bad_child`.
        let mut bad_child = current_test_record("bad-child", "bad-child");
        bad_child.round = 2;
        bad_child.evaluations[0].round = Some(2);
        bad_child.parent_id = Some("nonexistent-parent".to_string());
        assert!(append_record_locked(&ledger_path, None, &mut bad_child).is_err());
        assert!(bad_child.seq.is_none());

        let loaded = load_ledger(&ledger_path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(verify_chain(&loaded).status, ChainStatus::Valid);

        // CAS traversal guards reject bad extensions and malformed hashes.
        assert!(put_cas_object(tmp.path(), "../evil", b"x").is_err());
        assert!(get_cas_object(tmp.path(), "not-a-sha256", "patch").is_err());
    }
}
