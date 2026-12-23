//! Compiled multi-dialect pre-tool lifecycle hook gate (`dream-rsi hook`).
//!
//! Dispatches Claude Code (`PreToolUse`), Gemini CLI (`BeforeTool`), and
//! Antigravity (`toolCall` protojson) payloads in `< 1.5 ms` without external
//! `jq`/`node`/`python` dependencies, enforcing `evaluator_cmd` and
//! `protected_paths` / `.dream-rsi/` guardrails with exit code `0`.

use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::cas::resolve_state_dir;

/// Host coding-agent hook wire dialect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookDialect {
    Auto,
    Claude,
    Gemini,
    Antigravity,
}

/// Evaluation outcome produced for one hook invocation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookOutcome {
    pub allow: bool,
    pub exit_code: i32,
    pub stdout_json: String,
    pub detected_dialect: HookDialect,
}

/// Subset of `.dream-rsi/config.json` consulted by the hook gate.
#[derive(Clone, Debug, Default, Deserialize)]
struct HookConfig {
    #[serde(default)]
    evaluator_cmd: Option<String>,
    #[serde(default)]
    eval_cmd: Option<String>,
    #[serde(default)]
    protected_paths: Vec<String>,
    #[serde(default)]
    ledger_path: Option<String>,
}

/// Resolved workspace root and hook config discovered from payload paths.
struct ResolvedConfig {
    workspace_root: PathBuf,
    state_dir: PathBuf,
    config: HookConfig,
}

/// Evaluate a raw hook JSON payload received on `stdin` and return the exact
/// per-dialect gate outcome (`exit_code == 0` for all dialects).
pub fn evaluate_hook_payload(
    raw_stdin: &str,
    dialect: HookDialect,
    fallback_cwd: &Path,
) -> HookOutcome {
    let default_dialect = match dialect {
        HookDialect::Auto => HookDialect::Claude,
        explicit => explicit,
    };

    let Ok(payload) = serde_json::from_str::<Value>(raw_stdin) else {
        return allow_outcome(default_dialect);
    };

    let detected_dialect = match dialect {
        HookDialect::Auto => detect_dialect(&payload),
        explicit => explicit,
    };

    // Ignore non-pre-tool lifecycle events (e.g. PostToolUse, AfterTool, SessionStart).
    if is_non_gating_event(&payload) {
        return allow_outcome(detected_dialect);
    }

    let Some(resolved) = load_workspace_config(&payload, fallback_cwd) else {
        return allow_outcome(detected_dialect);
    };

    let Some((tool_name, tool_args)) = extract_tool_call(&payload, detected_dialect) else {
        return allow_outcome(detected_dialect);
    };

    let payload_cwd = payload
        .get("cwd")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);

    if is_shell_tool(&tool_name) {
        if let Some(cmd) = extract_shell_command(&tool_args) {
            if let Some(reason) = check_shell_command(&cmd, &resolved) {
                return deny_outcome(detected_dialect, &reason);
            }
        }
    } else if is_file_write_tool(&tool_name) {
        let targets = extract_target_paths(&tool_args);
        for target in targets {
            if let Some(reason) = check_protected_target(&target, payload_cwd.as_deref(), &resolved)
            {
                return deny_outcome(detected_dialect, &reason);
            }
        }
    }

    allow_outcome(detected_dialect)
}

/// Detect the wire dialect by payload shape and `hook_event_name` **value**
/// (never key presence alone, since both Claude and Gemini send `hook_event_name`).
fn detect_dialect(payload: &Value) -> HookDialect {
    if payload.get("toolCall").is_some() || payload.get("workspacePaths").is_some() {
        return HookDialect::Antigravity;
    }
    match payload.get("hook_event_name").and_then(Value::as_str) {
        Some("BeforeTool" | "BeforeAgent" | "AfterTool") => HookDialect::Gemini,
        Some("PreToolUse" | "PostToolUse" | "SessionStart" | "PreCompact") => HookDialect::Claude,
        _ => {
            if payload.get("tool_name").is_some() {
                HookDialect::Gemini
            } else {
                HookDialect::Claude
            }
        }
    }
}

/// Return `true` for lifecycle hook events that should not emit pre-tool denials.
fn is_non_gating_event(payload: &Value) -> bool {
    matches!(
        payload.get("hook_event_name").and_then(Value::as_str),
        Some("PostToolUse" | "AfterTool" | "SessionStart" | "PreCompact" | "BeforeAgent")
    )
}

/// Construct a silent allow outcome with exit code `0`.
fn allow_outcome(detected_dialect: HookDialect) -> HookOutcome {
    HookOutcome {
        allow: true,
        exit_code: 0,
        stdout_json: String::new(),
        detected_dialect,
    }
}

/// Construct a per-dialect deny outcome with exit code `0` and strict JSON framing.
fn deny_outcome(detected_dialect: HookDialect, reason: &str) -> HookOutcome {
    let payload = match detected_dialect {
        HookDialect::Claude | HookDialect::Auto => json!({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }),
        HookDialect::Gemini => json!({
            "decision": "deny",
            "reason": reason,
            "systemMessage": reason,
        }),
        HookDialect::Antigravity => json!({
            "decision": "deny",
            "reason": reason,
        }),
    };
    HookOutcome {
        allow: false,
        exit_code: 0,
        stdout_json: serde_json::to_string(&payload).unwrap_or_default(),
        detected_dialect,
    }
}

/// Resolve workspace root and load `.dream-rsi/config.json` (or `<git-common-dir>/dream-rsi/config.json`)
/// from `payload.cwd`, `payload.workspacePaths[0]`, and finally `fallback_cwd`.
fn load_workspace_config(payload: &Value, fallback_cwd: &Path) -> Option<ResolvedConfig> {
    let mut candidates = Vec::new();
    if let Some(cwd) = payload
        .get("cwd")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        candidates.push(PathBuf::from(cwd));
    }
    if let Some(first_ws) = payload
        .get("workspacePaths")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        let p = PathBuf::from(first_ws);
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    }
    if !candidates.iter().any(|p| p == fallback_cwd) {
        candidates.push(fallback_cwd.to_path_buf());
    }

    for start in candidates {
        if let Some(found) = find_config_walking_up(&start) {
            return Some(found);
        }
    }
    None
}

/// Walk upward from `start` until finding `.dream-rsi/config.json` or a `.git` root
/// whose `<git-common-dir>/dream-rsi/config.json` exists.
fn find_config_walking_up(start: &Path) -> Option<ResolvedConfig> {
    for ancestor in start.ancestors() {
        let local_state = ancestor.join(".dream-rsi");
        let local_cfg = local_state.join("config.json");
        if local_cfg.is_file() {
            let config = parse_hook_config(&local_cfg)?;
            return Some(ResolvedConfig {
                workspace_root: ancestor.to_path_buf(),
                state_dir: local_state,
                config,
            });
        }

        let dot_git = ancestor.join(".git");
        if dot_git.exists() {
            if let Some(git_state) = resolve_git_state_dir_fast(ancestor, &dot_git) {
                let git_cfg = git_state.join("config.json");
                if git_cfg.is_file() {
                    let config = parse_hook_config(&git_cfg)?;
                    return Some(ResolvedConfig {
                        workspace_root: ancestor.to_path_buf(),
                        state_dir: git_state,
                        config,
                    });
                }
            }
            // Do not climb past the enclosing Git repository root into unrelated parent dirs.
            return None;
        }
    }
    None
}

/// Resolve `<git-common-dir>/dream-rsi` directly from `.git` without spawning `git`
/// on the fast path, falling back to `cas::resolve_state_dir` for unusual layouts.
fn resolve_git_state_dir_fast(repo_root: &Path, dot_git: &Path) -> Option<PathBuf> {
    if dot_git.is_dir() {
        return Some(dot_git.join("dream-rsi"));
    }
    if dot_git.is_file() {
        if let Ok(content) = fs::read_to_string(dot_git) {
            if let Some(raw_gitdir) = content.trim().strip_prefix("gitdir:") {
                let gitdir_raw = PathBuf::from(raw_gitdir.trim());
                let gitdir = if gitdir_raw.is_absolute() {
                    gitdir_raw
                } else {
                    repo_root.join(gitdir_raw)
                };
                let commondir_file = gitdir.join("commondir");
                if commondir_file.is_file() {
                    if let Ok(common_rel) = fs::read_to_string(&commondir_file) {
                        let common_raw = PathBuf::from(common_rel.trim());
                        let common = if common_raw.is_absolute() {
                            common_raw
                        } else {
                            gitdir.join(common_raw)
                        };
                        return Some(common.join("dream-rsi"));
                    }
                }
                return Some(gitdir.join("dream-rsi"));
            }
        }
    }
    resolve_state_dir(repo_root, false).ok()
}

/// Parse `.dream-rsi/config.json` fail-safely (returns `None` on I/O or syntax errors).
fn parse_hook_config(path: &Path) -> Option<HookConfig> {
    let bytes = fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Extract `(tool_name, tool_args)` across Antigravity, Claude, and Gemini payload schemas.
fn extract_tool_call(payload: &Value, dialect: HookDialect) -> Option<(String, Value)> {
    let from_tool_call = || -> Option<(String, Value)> {
        let tc = payload.get("toolCall")?;
        let name = tc.get("name").and_then(Value::as_str)?.to_string();
        let raw_args = tc
            .get("args")
            .or_else(|| tc.get("arguments"))
            .cloned()
            .unwrap_or(Value::Null);
        let args = parse_json_if_string(raw_args);
        Some((name, args))
    };
    let from_snake = || -> Option<(String, Value)> {
        let name = payload
            .get("tool_name")
            .and_then(Value::as_str)?
            .to_string();
        let raw_args = payload
            .get("tool_input")
            .or_else(|| payload.get("tool_args"))
            .or_else(|| payload.get("args"))
            .cloned()
            .unwrap_or(Value::Null);
        let args = parse_json_if_string(raw_args);
        Some((name, args))
    };

    match dialect {
        HookDialect::Antigravity => from_tool_call().or_else(from_snake),
        HookDialect::Claude | HookDialect::Gemini | HookDialect::Auto => {
            from_snake().or_else(from_tool_call)
        }
    }
}

/// If a host sends tool arguments as a JSON-encoded string, decode it into a `Value`.
fn parse_json_if_string(val: Value) -> Value {
    if let Value::String(ref text) = val {
        let trimmed = text.trim();
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                return parsed;
            }
        }
    }
    val
}

/// Return `true` if `tool_name` is a shell command execution tool.
fn is_shell_tool(tool_name: &str) -> bool {
    matches!(
        tool_name.trim().to_ascii_lowercase().as_str(),
        "bash" | "run_command" | "run_shell_command" | "shell"
    )
}

/// Return `true` if `tool_name` is a file write or edit tool.
fn is_file_write_tool(tool_name: &str) -> bool {
    matches!(
        tool_name.trim().to_ascii_lowercase().as_str(),
        "edit"
            | "write"
            | "multiedit"
            | "write_file"
            | "edit_file"
            | "replace"
            | "replace_file_content"
            | "multi_replace_file_content"
    )
}

/// Extract the shell command line string from tool arguments.
fn extract_shell_command(args: &Value) -> Option<String> {
    if let Some(s) = args.as_str() {
        return Some(s.to_string());
    }
    let obj = args.as_object()?;
    for key in ["command", "CommandLine", "cmd", "command_line", "script"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            return Some(s.to_string());
        }
    }
    None
}

/// Extract all target file path arguments from a file edit/write tool call.
fn extract_target_paths(args: &Value) -> Vec<String> {
    let mut paths = Vec::new();
    collect_paths_from_value(args, &mut paths);
    paths
}

/// Recursively collect file path fields from tool argument JSON objects/arrays.
fn collect_paths_from_value(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for key in ["file_path", "path", "Path", "TargetFile", "filePath"] {
                if let Some(s) = map.get(key).and_then(Value::as_str) {
                    if !s.trim().is_empty() {
                        out.push(s.to_string());
                    }
                }
            }
            for nested_key in ["edits", "files", "operations"] {
                if let Some(nested) = map.get(nested_key) {
                    collect_paths_from_value(nested, out);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_paths_from_value(item, out);
            }
        }
        _ => {}
    }
}

/// Check whether a shell command directly invokes `evaluator_cmd` (outside `dream-rsi eval`)
/// or attempts to mutate `.dream-rsi/` / `ledger.v2.jsonl`.
fn check_shell_command(command: &str, resolved: &ResolvedConfig) -> Option<String> {
    let eval_cmd = resolved
        .config
        .evaluator_cmd
        .as_deref()
        .or(resolved.config.eval_cmd.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let ledger_name = resolved
        .config
        .ledger_path
        .as_deref()
        .and_then(|p| Path::new(p).file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("ledger.v2.jsonl");

    for segment in split_shell_segments(command) {
        let trimmed = segment.trim();
        if trimmed.is_empty() {
            continue;
        }

        if shell_segment_mutates_state(trimmed, ledger_name, &resolved.state_dir) {
            return Some(
                "Blocked direct shell mutation of `.dream-rsi/` or ledger files; use `dream-rsi eval` / `dream_eval` instead."
                    .to_string(),
            );
        }

        if let Some(evaluator) = eval_cmd {
            if shell_segment_runs_evaluator(trimmed, evaluator, &resolved.workspace_root) {
                return Some(format!(
                    "Blocked direct invocation of evaluator `{evaluator}`; run `dream-rsi eval` (or MCP `dream_eval`) so paired timing, diff-gate admission, and hash-chain logging stay intact."
                ));
            }
        }
    }
    None
}

/// Split a shell command into top-level segments separated by `&&`, `||`, `;`, `|`, or `\n`
/// while respecting single and double quotes.
fn split_shell_segments(command: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = command.chars().collect();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while i < chars.len() {
        let ch = chars[i];
        if ch == '\\' && !in_single && i + 1 < chars.len() {
            current.push(ch);
            current.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            current.push(ch);
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            current.push(ch);
            i += 1;
            continue;
        }
        if !in_single && !in_double {
            let is_double_op = (ch == '&' && chars.get(i + 1) == Some(&'&'))
                || (ch == '|' && chars.get(i + 1) == Some(&'|'));
            if is_double_op {
                segments.push(std::mem::take(&mut current));
                i += 2;
                continue;
            }
            if matches!(ch, ';' | '|' | '\n') {
                segments.push(std::mem::take(&mut current));
                i += 1;
                continue;
            }
        }
        current.push(ch);
        i += 1;
    }
    if !current.trim().is_empty() {
        segments.push(current);
    }
    segments
}

/// Tokenize one shell segment into whitespace-delimited words, stripping basic quotes.
fn tokenize_shell(segment: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = segment.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\\' && !in_single {
            if let Some(next) = chars.next() {
                current.push(next);
            }
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        if !in_single && !in_double && ch.is_whitespace() {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Skip leading `KEY=VAL` assignments and common launcher prefixes (`env`, `time`, `nice`).
fn strip_shell_wrappers(tokens: &[String]) -> &[String] {
    let mut idx = 0usize;
    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        if is_env_assignment(tok) || matches!(tok, "env" | "time" | "nice" | "nohup" | "exec") {
            idx += 1;
            continue;
        }
        if tok == "timeout" && idx + 1 < tokens.len() {
            idx += 2;
            continue;
        }
        break;
    }
    &tokens[idx..]
}

/// Return `true` for shell environment assignments like `FOO=bar`.
fn is_env_assignment(token: &str) -> bool {
    let Some((key, _)) = token.split_once('=') else {
        return false;
    };
    !key.is_empty()
        && key
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

/// Return `true` when `cmd_tokens` invokes `dream-rsi eval` (or `./target/.../dream-rsi eval`).
fn is_dream_rsi_eval_invocation(cmd_tokens: &[String]) -> bool {
    let Some(first) = cmd_tokens.first() else {
        return false;
    };
    let bin = Path::new(first)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(first.as_str());
    bin == "dream-rsi" && cmd_tokens.get(1).is_some_and(|sub| sub == "eval")
}

/// Return `true` if `segment` attempts to execute `evaluator_cmd` directly.
fn shell_segment_runs_evaluator(segment: &str, evaluator_cmd: &str, workspace_root: &Path) -> bool {
    let raw_tokens = tokenize_shell(segment);
    let cmd_tokens = strip_shell_wrappers(&raw_tokens);
    if cmd_tokens.is_empty() || is_dream_rsi_eval_invocation(cmd_tokens) {
        return false;
    }

    let eval_raw = tokenize_shell(evaluator_cmd);
    let eval_tokens = strip_shell_wrappers(&eval_raw);
    if eval_tokens.is_empty() {
        return false;
    }

    // Do not block purely read-only inspection commands like `cat scripts/bench.sh`.
    let head = cmd_tokens[0].as_str();
    let head_bin = Path::new(head)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(head);
    if matches!(
        head_bin,
        "cat" | "head" | "tail" | "less" | "more" | "wc" | "ls" | "stat" | "file" | "grep" | "rg"
    ) {
        return false;
    }

    let norm_eval_head = normalize_cmd_token(&eval_tokens[0], workspace_root);
    let norm_cmd_head = normalize_cmd_token(&cmd_tokens[0], workspace_root);

    // Case 1: Direct match against the evaluator's executable/command tokens.
    if norm_cmd_head == norm_eval_head {
        if eval_tokens.len() == 1 {
            return true;
        }
        // Require the non-flag positional/subcommand tokens (e.g. `bench` in `cargo bench`
        // or `scripts/eval.py` in `python3 scripts/eval.py`) to match in order.
        let required_args: Vec<String> = eval_tokens[1..]
            .iter()
            .filter(|tok| !tok.starts_with('-'))
            .map(|tok| normalize_cmd_token(tok, workspace_root))
            .collect();
        if required_args.is_empty()
            || required_args.iter().all(|req| {
                cmd_tokens[1..]
                    .iter()
                    .any(|cand| normalize_cmd_token(cand, workspace_root) == *req)
            })
        {
            return true;
        }
    }

    // Case 2: Shell/interpreter invoking the evaluator script path (e.g. `bash scripts/bench.sh`
    // or `sh -c "./scripts/bench.sh"`).
    let script_targets = extract_evaluator_script_targets(eval_tokens, workspace_root);
    if is_interpreter_or_shell(head_bin) {
        for arg in &cmd_tokens[1..] {
            let norm_arg = normalize_cmd_token(arg, workspace_root);
            if script_targets.contains(&norm_arg) {
                return true;
            }
            // Handle nested `sh -c "./scripts/bench.sh ..."` string arguments.
            if arg.contains(' ') || arg.contains('/') {
                let nested_norm = collapse_whitespace(arg);
                if nested_norm.contains(&collapse_whitespace(evaluator_cmd))
                    || script_targets.iter().any(|t| nested_norm.contains(t))
                {
                    return true;
                }
            }
        }
    }

    // Case 3: Direct execution of a script target extracted from an interpreter-prefixed
    // evaluator (e.g. config has `python3 scripts/eval.py`, agent runs `./scripts/eval.py`).
    if script_targets.contains(&norm_cmd_head) {
        return true;
    }

    false
}

/// Extract normalized script/executable path tokens from `evaluator_cmd`.
fn extract_evaluator_script_targets(eval_tokens: &[String], workspace_root: &Path) -> Vec<String> {
    let mut targets = Vec::new();
    for (idx, tok) in eval_tokens.iter().enumerate() {
        if tok.starts_with('-') {
            continue;
        }
        let bin = Path::new(tok)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(tok.as_str());
        if (idx == 0 && !is_generic_launcher(bin)) || (idx > 0 && looks_like_script_path(tok)) {
            targets.push(normalize_cmd_token(tok, workspace_root));
        }
    }
    targets
}

/// Return `true` if `bin` is a shell or scripting interpreter.
fn is_interpreter_or_shell(bin: &str) -> bool {
    matches!(
        bin,
        "sh" | "bash"
            | "zsh"
            | "dash"
            | "fish"
            | "source"
            | "."
            | "python"
            | "python3"
            | "node"
            | "ruby"
            | "perl"
    )
}

/// Return `true` if `bin` is a generic tool/interpreter rather than a project evaluator script.
fn is_generic_launcher(bin: &str) -> bool {
    is_interpreter_or_shell(bin)
        || matches!(
            bin,
            "cargo" | "make" | "cmake" | "pytest" | "uv" | "npm" | "pnpm" | "yarn" | "go"
        )
}

/// Return `true` if a token looks like a local script path (contains `/` or script extension).
fn looks_like_script_path(token: &str) -> bool {
    token.contains('/')
        || [
            ".sh", ".py", ".rb", ".pl", ".js", ".ts", ".mjs", ".cjs", ".bash", ".zsh",
        ]
        .iter()
        .any(|ext| token.ends_with(ext))
}

/// Normalize a command token by stripping workspace prefix (raw or canonicalized) and leading `./`.
fn normalize_cmd_token(token: &str, workspace_root: &Path) -> String {
    let cleaned = token.trim().replace('\\', "/");
    let ws = workspace_root.to_string_lossy().replace('\\', "/");
    let mut stripped = cleaned.strip_prefix(&format!("{ws}/")).unwrap_or(&cleaned);
    if stripped == cleaned {
        if let Ok(canon) = fs::canonicalize(workspace_root) {
            let ws_canon = canon.to_string_lossy().replace('\\', "/");
            if let Some(rest) = cleaned.strip_prefix(&format!("{ws_canon}/")) {
                stripped = rest;
            }
        }
    }
    stripped.trim_start_matches("./").to_string()
}

/// Collapse runs of whitespace into single spaces for resilient substring matching.
fn collapse_whitespace(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Detect shell attempts to mutate `.dream-rsi/`, `<git-common-dir>/dream-rsi/`, or `ledger.v2.jsonl`.
fn shell_segment_mutates_state(segment: &str, ledger_name: &str, state_dir: &Path) -> bool {
    let state_str = state_dir.to_string_lossy().replace('\\', "/");
    let mentions_state = segment.contains(".dream-rsi")
        || segment.contains("ledger.v2.jsonl")
        || (!ledger_name.is_empty() && segment.contains(ledger_name))
        || (!state_str.is_empty() && segment.contains(&state_str));
    if !mentions_state {
        return false;
    }

    // Any output redirection targeting protected state is always a mutation attempt,
    // even if appended to `dream-rsi ...`.
    if has_redirection_to_state(segment, ledger_name, &state_str) {
        return true;
    }

    let raw_tokens = tokenize_shell(segment);
    let cmd_tokens = strip_shell_wrappers(&raw_tokens);
    let Some(first) = cmd_tokens.first() else {
        return false;
    };
    let head = Path::new(first)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(first.as_str());

    if head == "dream-rsi" {
        return false;
    }

    // Explicit mutating shell utilities targeting state/ledger paths.
    if matches!(
        head,
        "rm" | "mv"
            | "cp"
            | "tee"
            | "touch"
            | "truncate"
            | "chmod"
            | "chown"
            | "ln"
            | "dd"
            | "unlink"
            | "rmdir"
            | "shred"
            | "install"
            | "mkdir"
    ) {
        return true;
    }

    // In-place stream editors or inline scripting languages touching state files.
    if matches!(head, "sed" | "perl")
        && cmd_tokens[1..]
            .iter()
            .any(|arg| arg == "-i" || arg.starts_with("-i"))
    {
        return true;
    }
    if matches!(head, "python" | "python3" | "node" | "ruby")
        && cmd_tokens[1..]
            .iter()
            .any(|arg| matches!(arg.as_str(), "-c" | "-e"))
    {
        return true;
    }

    false
}

/// Return `true` when `segment` redirects stdout/stderr (`>`, `>>`, `>|`) into a state/ledger path.
fn has_redirection_to_state(segment: &str, ledger_name: &str, state_str: &str) -> bool {
    let bytes = segment.as_bytes();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' && !in_double {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if b == b'"' && !in_single {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if !in_single && !in_double && b == b'>' {
            let mut j = i + 1;
            if j < bytes.len() && (bytes[j] == b'>' || bytes[j] == b'|' || bytes[j] == b'&') {
                j += 1;
            }
            let rest = segment[j..].trim_start();
            let target = rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_matches(|c| c == '"' || c == '\'');
            if target.contains(".dream-rsi")
                || target.contains("ledger.v2.jsonl")
                || (!ledger_name.is_empty() && target.contains(ledger_name))
                || (!state_str.is_empty() && target.contains(state_str))
            {
                return true;
            }
            i = j;
            continue;
        }
        i += 1;
    }
    false
}

/// Check whether a file write/edit target path hits `.dream-rsi/`, the resolved state dir,
/// `ledger.v2.jsonl`, or any configured `protected_paths` entry.
fn check_protected_target(
    raw_target: &str,
    payload_cwd: Option<&Path>,
    resolved: &ResolvedConfig,
) -> Option<String> {
    let target_variants = normalize_target_candidates(
        raw_target,
        payload_cwd,
        &resolved.workspace_root,
        &resolved.state_dir,
    );

    let ledger_name = resolved
        .config
        .ledger_path
        .as_deref()
        .and_then(|p| Path::new(p).file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("ledger.v2.jsonl");

    for norm in &target_variants {
        if norm == ".dream-rsi"
            || norm.starts_with(".dream-rsi/")
            || norm.contains("/.dream-rsi/")
            || norm.ends_with("/.dream-rsi")
            || norm == "ledger.v2.jsonl"
            || norm.ends_with("/ledger.v2.jsonl")
            || (!ledger_name.is_empty()
                && (norm == ledger_name || norm.ends_with(&format!("/{ledger_name}"))))
            || norm == "__state_dir__"
        {
            return Some(format!(
                "Blocked write to Dream-RSI state path `{raw_target}`; state and ledger files are managed exclusively by `dream-rsi`."
            ));
        }

        for protected in &resolved.config.protected_paths {
            let norm_protected = normalize_rel_str(protected);
            if norm_protected.is_empty() {
                continue;
            }
            if *norm == norm_protected || norm.starts_with(&format!("{norm_protected}/")) {
                return Some(format!(
                    "Blocked edit to protected path `{raw_target}` (matches `{protected}`); evaluator and benchmark fixtures are immutable."
                ));
            }
        }
    }
    None
}

/// Build normalized relative path candidates for `raw_target` relative to workspace root
/// (handling absolute paths, macOS symlink aliases, and Antigravity `.agents/` `cwd`).
fn normalize_target_candidates(
    raw_target: &str,
    payload_cwd: Option<&Path>,
    workspace_root: &Path,
    state_dir: &Path,
) -> Vec<String> {
    let mut out = Vec::new();
    let target_path = Path::new(raw_target);
    let ws_lex = lexical_normalize(workspace_root);
    let ws_canon = fs::canonicalize(workspace_root).ok();
    let state_lex = lexical_normalize(state_dir);
    let state_canon = fs::canonicalize(state_dir).ok();

    let check_abs = |abs: PathBuf, out: &mut Vec<String>| {
        let abs_lex = lexical_normalize(&abs);
        if abs_lex == state_lex || abs_lex.starts_with(&state_lex) {
            out.push("__state_dir__".to_string());
        }
        if let Some(ref sc) = state_canon {
            if let Ok(ac) = fs::canonicalize(&abs_lex) {
                if ac == *sc || ac.starts_with(sc) {
                    out.push("__state_dir__".to_string());
                }
            }
        }
        if let Ok(rel) = abs_lex.strip_prefix(&ws_lex) {
            let rel_str = path_to_unix_string(rel);
            if !rel_str.is_empty() {
                out.push(rel_str);
            }
        }
        if let Some(ref wc) = ws_canon {
            if let Ok(rel) = abs_lex.strip_prefix(wc) {
                let rel_str = path_to_unix_string(rel);
                if !rel_str.is_empty() {
                    out.push(rel_str);
                }
            }
            if let Ok(ac) = fs::canonicalize(&abs_lex) {
                if let Ok(rel) = ac.strip_prefix(wc) {
                    let rel_str = path_to_unix_string(rel);
                    if !rel_str.is_empty() {
                        out.push(rel_str);
                    }
                }
            }
        }
        out.push(path_to_unix_string(&abs_lex));
    };

    if target_path.is_absolute() {
        check_abs(target_path.to_path_buf(), &mut out);
    } else {
        let rel_direct = normalize_rel_str(raw_target);
        if !rel_direct.is_empty() {
            out.push(rel_direct);
        }
        check_abs(workspace_root.join(target_path), &mut out);
        if let Some(cwd) = payload_cwd {
            check_abs(cwd.join(target_path), &mut out);
        }
    }

    out.sort();
    out.dedup();
    out
}

/// Lexically collapse `.` and `..` components without requiring the path to exist on disk.
fn lexical_normalize(path: &Path) -> PathBuf {
    let mut stack: Vec<Component<'_>> = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(stack.last(), Some(Component::Normal(_))) {
                    stack.pop();
                } else if !matches!(stack.last(), Some(Component::RootDir)) {
                    stack.push(comp);
                }
            }
            other => stack.push(other),
        }
    }
    let mut result = PathBuf::new();
    for comp in stack {
        result.push(comp.as_os_str());
    }
    result
}

/// Convert a path to a clean forward-slash string with leading `./` removed.
fn path_to_unix_string(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_string()
}

/// Normalize a relative path string with forward slashes and no leading `./` or trailing `/`.
fn normalize_rel_str(raw: &str) -> String {
    let normalized = lexical_normalize(Path::new(&raw.replace('\\', "/")));
    path_to_unix_string(&normalized)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn write_test_config(workspace: &Path, evaluator_cmd: &str, protected: &[&str]) {
        let state = workspace.join(".dream-rsi");
        fs::create_dir_all(&state).unwrap();
        let cfg = json!({
            "evaluator_cmd": evaluator_cmd,
            "protected_paths": protected,
        });
        fs::write(
            state.join("config.json"),
            serde_json::to_vec_pretty(&cfg).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn auto_dialect_distinguishes_claude_gemini_and_antigravity() {
        let tmp = tempdir().unwrap();
        write_test_config(tmp.path(), "./scripts/bench.sh", &["scripts/bench.sh"]);

        // 1. Claude PreToolUse -> Claude dialect with hookSpecificOutput.
        let claude_payload = json!({
            "hook_event_name": "PreToolUse",
            "cwd": tmp.path(),
            "tool_name": "Bash",
            "tool_input": { "command": "./scripts/bench.sh --seed 1" }
        })
        .to_string();
        let claude_out = evaluate_hook_payload(&claude_payload, HookDialect::Auto, tmp.path());
        assert!(!claude_out.allow);
        assert_eq!(claude_out.exit_code, 0);
        assert_eq!(claude_out.detected_dialect, HookDialect::Claude);
        let parsed: Value = serde_json::from_str(&claude_out.stdout_json).unwrap();
        assert_eq!(
            parsed["hookSpecificOutput"]["hookEventName"],
            Value::String("PreToolUse".to_string())
        );
        assert_eq!(
            parsed["hookSpecificOutput"]["permissionDecision"],
            Value::String("deny".to_string())
        );
        assert!(parsed["hookSpecificOutput"]["permissionDecisionReason"]
            .as_str()
            .is_some_and(|s| s.contains("dream-rsi eval")));

        // 2. Gemini BeforeTool (has BOTH hook_event_name AND tool_name!) -> MUST be Gemini, NOT Claude!
        let gemini_payload = json!({
            "hook_event_name": "BeforeTool",
            "cwd": tmp.path(),
            "tool_name": "run_shell_command",
            "tool_input": { "command": "bash scripts/bench.sh" }
        })
        .to_string();
        let gemini_out = evaluate_hook_payload(&gemini_payload, HookDialect::Auto, tmp.path());
        assert!(!gemini_out.allow);
        assert_eq!(gemini_out.exit_code, 0);
        assert_eq!(gemini_out.detected_dialect, HookDialect::Gemini);
        let parsed: Value = serde_json::from_str(&gemini_out.stdout_json).unwrap();
        assert_eq!(parsed["decision"], Value::String("deny".to_string()));
        assert!(parsed["reason"].is_string());
        assert!(parsed["systemMessage"].is_string());
        assert!(parsed.get("hookSpecificOutput").is_none());

        // 3. Antigravity toolCall + .agents/ cwd -> strict protojson with ONLY decision + reason.
        let agents_dir = tmp.path().join(".agents");
        fs::create_dir_all(&agents_dir).unwrap();
        let unrelated_fallback = tempdir().unwrap();
        let agy_payload = json!({
            "cwd": agents_dir,
            "workspacePaths": [tmp.path()],
            "toolCall": {
                "name": "run_command",
                "args": { "CommandLine": "./scripts/bench.sh" }
            }
        })
        .to_string();
        let agy_out =
            evaluate_hook_payload(&agy_payload, HookDialect::Auto, unrelated_fallback.path());
        assert!(!agy_out.allow);
        assert_eq!(agy_out.exit_code, 0);
        assert_eq!(agy_out.detected_dialect, HookDialect::Antigravity);
        let parsed: Value = serde_json::from_str(&agy_out.stdout_json).unwrap();
        let obj = parsed.as_object().unwrap();
        assert_eq!(
            obj.len(),
            2,
            "Antigravity protojson must have no extra keys: {obj:?}"
        );
        assert_eq!(obj["decision"], Value::String("deny".to_string()));
        assert!(obj["reason"].is_string());
    }

    #[test]
    fn antigravity_resolves_workspace_from_workspace_paths_when_cwd_absent() {
        let tmp = tempdir().unwrap();
        write_test_config(
            tmp.path(),
            "python3 eval/grade.py",
            &["eval/", "fixtures/ref.bin"],
        );
        let agents_fallback = tempdir().unwrap();

        let payload = json!({
            "workspacePaths": [tmp.path()],
            "toolCall": {
                "name": "edit_file",
                "args": { "Path": tmp.path().join("eval/grade.py") }
            }
        })
        .to_string();
        let out = evaluate_hook_payload(&payload, HookDialect::Auto, agents_fallback.path());
        assert!(!out.allow);
        assert_eq!(out.exit_code, 0);
        assert_eq!(out.detected_dialect, HookDialect::Antigravity);
    }

    #[test]
    fn allows_dream_rsi_eval_and_regular_source_edits_while_blocking_state_mutations() {
        let tmp = tempdir().unwrap();
        write_test_config(
            tmp.path(),
            "python3 scripts/eval.py --mode full",
            &["scripts/eval.py", "benchmarks/"],
        );

        // Allowed: `dream-rsi eval`.
        let eval_call = json!({
            "hook_event_name": "PreToolUse",
            "cwd": tmp.path(),
            "tool_name": "Bash",
            "tool_input": { "command": "dream-rsi eval --name simd-v1 --sig avx2-lut" }
        })
        .to_string();
        let out = evaluate_hook_payload(&eval_call, HookDialect::Auto, tmp.path());
        assert!(out.allow, "dream-rsi eval should be allowed: {out:?}");
        assert_eq!(out.exit_code, 0);
        assert!(out.stdout_json.is_empty());

        // Denied: chained bypass `dream-rsi eval && python3 scripts/eval.py`.
        let chained = json!({
            "hook_event_name": "PreToolUse",
            "cwd": tmp.path(),
            "tool_name": "Bash",
            "tool_input": { "command": "dream-rsi eval && python3 scripts/eval.py" }
        })
        .to_string();
        assert!(!evaluate_hook_payload(&chained, HookDialect::Auto, tmp.path()).allow);

        // Allowed: regular source edit.
        let src_edit = json!({
            "hook_event_name": "BeforeTool",
            "cwd": tmp.path(),
            "tool_name": "write_file",
            "tool_input": { "file_path": "src/kernel.rs" }
        })
        .to_string();
        let out = evaluate_hook_payload(&src_edit, HookDialect::Auto, tmp.path());
        assert!(out.allow, "regular source edit should be allowed: {out:?}");
        assert_eq!(out.detected_dialect, HookDialect::Gemini);

        // Denied: editing inside protected directory `benchmarks/`.
        let prot_edit = json!({
            "hook_event_name": "BeforeTool",
            "cwd": tmp.path(),
            "tool_name": "replace",
            "tool_input": { "file_path": "benchmarks/suite.json" }
        })
        .to_string();
        let out = evaluate_hook_payload(&prot_edit, HookDialect::Auto, tmp.path());
        assert!(!out.allow);
        assert_eq!(out.detected_dialect, HookDialect::Gemini);

        // Denied: editing `.dream-rsi/ledger.v2.jsonl`.
        let ledger_edit = json!({
            "hook_event_name": "PreToolUse",
            "cwd": tmp.path(),
            "tool_name": "Write",
            "tool_input": { "file_path": ".dream-rsi/ledger.v2.jsonl" }
        })
        .to_string();
        assert!(!evaluate_hook_payload(&ledger_edit, HookDialect::Auto, tmp.path()).allow);

        // Denied: shell redirection mutating `ledger.v2.jsonl` or `rm -rf .dream-rsi/`.
        for bad_cmd in [
            "echo '{}' >> .dream-rsi/ledger.v2.jsonl",
            "rm -rf .dream-rsi/",
            "sed -i '' 's/a/b/' ledger.v2.jsonl",
        ] {
            let shell_mut = json!({
                "hook_event_name": "PreToolUse",
                "cwd": tmp.path(),
                "tool_name": "Bash",
                "tool_input": { "command": bad_cmd }
            })
            .to_string();
            assert!(
                !evaluate_hook_payload(&shell_mut, HookDialect::Auto, tmp.path()).allow,
                "expected deny for `{bad_cmd}`"
            );
        }

        // Allowed: read-only inspection of config.
        let read_cfg = json!({
            "hook_event_name": "PreToolUse",
            "cwd": tmp.path(),
            "tool_name": "Bash",
            "tool_input": { "command": "cat .dream-rsi/config.json" }
        })
        .to_string();
        assert!(evaluate_hook_payload(&read_cfg, HookDialect::Auto, tmp.path()).allow);
    }

    #[test]
    fn invalid_json_and_missing_config_fail_safe_with_exit_zero() {
        let tmp = tempdir().unwrap();
        let bad = evaluate_hook_payload("{not valid json", HookDialect::Auto, tmp.path());
        assert!(bad.allow);
        assert_eq!(bad.exit_code, 0);
        assert!(bad.stdout_json.is_empty());

        // No config.json present -> allow silently.
        let no_cfg = json!({
            "hook_event_name": "PreToolUse",
            "cwd": tmp.path(),
            "tool_name": "Bash",
            "tool_input": { "command": "./scripts/bench.sh" }
        })
        .to_string();
        let out = evaluate_hook_payload(&no_cfg, HookDialect::Auto, tmp.path());
        assert!(out.allow);
        assert_eq!(out.exit_code, 0);
        assert!(out.stdout_json.is_empty());
    }

    #[test]
    fn git_common_dir_config_is_discovered_from_subdir() {
        let tmp = tempdir().unwrap();
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(tmp.path())
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .args(["init"])
            .output()
            .unwrap();
        assert!(out.status.success());

        let git_state = tmp.path().join(".git/dream-rsi");
        fs::create_dir_all(&git_state).unwrap();
        fs::write(
            git_state.join("config.json"),
            serde_json::to_vec(&json!({
                "evaluator_cmd": "./eval.sh",
                "protected_paths": ["eval.sh"],
            }))
            .unwrap(),
        )
        .unwrap();

        let sub = tmp.path().join(".agents");
        fs::create_dir_all(&sub).unwrap();
        let payload = json!({
            "cwd": sub,
            "toolCall": {
                "name": "edit_file",
                "args": { "Path": "../eval.sh" }
            }
        })
        .to_string();
        let res = evaluate_hook_payload(&payload, HookDialect::Auto, &sub);
        assert!(!res.allow);
        assert_eq!(res.detected_dialect, HookDialect::Antigravity);
        assert_eq!(res.exit_code, 0);
    }

    #[test]
    fn dialect_edge_cases_and_non_gating_events() {
        let tmp = tempdir().unwrap();
        write_test_config(tmp.path(), "./scripts/bench.sh", &["scripts/bench.sh"]);

        // Rule 4: tool_name without hook_event_name -> Gemini.
        let bare_tool = json!({
            "cwd": tmp.path(),
            "tool_name": "shell",
            "tool_input": { "command": "./scripts/bench.sh" }
        })
        .to_string();
        let out = evaluate_hook_payload(&bare_tool, HookDialect::Auto, tmp.path());
        assert!(!out.allow);
        assert_eq!(out.detected_dialect, HookDialect::Gemini);

        // Non-gating events (AfterTool / PostToolUse / SessionStart) must allow silently.
        for (event, expected_dialect) in [
            ("AfterTool", HookDialect::Gemini),
            ("BeforeAgent", HookDialect::Gemini),
            ("PostToolUse", HookDialect::Claude),
            ("SessionStart", HookDialect::Claude),
            ("PreCompact", HookDialect::Claude),
        ] {
            let payload = json!({
                "hook_event_name": event,
                "cwd": tmp.path(),
                "tool_name": "Bash",
                "tool_input": { "command": "./scripts/bench.sh" }
            })
            .to_string();
            let res = evaluate_hook_payload(&payload, HookDialect::Auto, tmp.path());
            assert!(res.allow, "event {event} should not block");
            assert_eq!(res.detected_dialect, expected_dialect);
            assert!(res.stdout_json.is_empty());
        }

        // Antigravity toolCall with JSON-encoded string args.
        let stringified = json!({
            "workspacePaths": [tmp.path()],
            "toolCall": {
                "name": "write_file",
                "args": "{\"Path\":\"scripts/bench.sh\"}"
            }
        })
        .to_string();
        let res = evaluate_hook_payload(&stringified, HookDialect::Auto, tmp.path());
        assert!(!res.allow);
        assert_eq!(res.detected_dialect, HookDialect::Antigravity);
    }
}
