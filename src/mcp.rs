//! Zero-dependency synchronous newline-delimited `stdio` MCP server (`dream-rsi mcp`).
//!
//! Uses only Rust stdlib (`std::io`, `std::sync`, `std::thread`) and `serde_json`
//! (zero `tokio`, zero `rmcp`, zero extra crates). Handles `notifications/cancelled`
//! immediately on a dedicated `stdin` reader thread so long-running `dream_eval`
//! benchmarks terminate cooperatively, and streams `notifications/progress` per
//! AB-BA seed whenever `_meta.progressToken` is supplied.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

use anyhow::Result;
use serde_json::{json, Value};

use crate::cas::{get_cas_object, list_active_leases};
use crate::crossover::discover_crossovers;
use crate::diff_sketch::extract_diff_sketch;
use crate::harness::{
    capture_workspace_patch, eval_workspace, load_config, load_ledger_if_present,
    load_noise_if_present, next_assignment, resolve_exec_dir, EvalRequest, EvalStatus,
    ProgressCallback, TokenUsage,
};
use crate::intake::{decide_admission, AdmissionPolicy, AdmissionStatus, CandidateIntake};
use crate::model::{normalize_text, MechanismProvenance, MechanismRecord, Origin};

/// Default MCP protocol version advertised when the client sends an unknown version.
const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";

/// Supported MCP protocol versions echoed verbatim on `initialize`.
const SUPPORTED_PROTOCOL_VERSIONS: [&str; 2] = ["2025-03-26", "2024-11-05"];

/// Shared cancellation registry updated asynchronously by the `stdin` reader thread.
#[derive(Default)]
struct CancelRegistry {
    active: BTreeMap<String, Arc<AtomicBool>>,
    early_cancelled: BTreeSet<String>,
}

impl CancelRegistry {
    /// Register an active request ID and return its cooperative cancellation flag.
    fn register(&mut self, key: String) -> Arc<AtomicBool> {
        let already = self.early_cancelled.remove(&key);
        let flag = Arc::new(AtomicBool::new(already));
        self.active.insert(key, Arc::clone(&flag));
        flag
    }

    /// Trigger cancellation immediately for `key` (or remember it if the request has
    /// not yet been dequeued by the dispatcher thread).
    fn cancel(&mut self, key: &str) {
        if let Some(flag) = self.active.get(key) {
            flag.store(true, Ordering::SeqCst);
        } else {
            self.early_cancelled.insert(key.to_string());
        }
    }

    /// Trigger cancellation for every currently active in-flight request.
    fn cancel_all(&mut self) {
        for flag in self.active.values() {
            flag.store(true, Ordering::SeqCst);
        }
    }

    /// Remove `key` once its tool call completes.
    fn unregister(&mut self, key: &str) {
        self.active.remove(key);
        self.early_cancelled.remove(key);
    }
}

/// RAII guard removing a request ID from `CancelRegistry` on scope exit.
struct ActiveRequestGuard {
    registry: Arc<Mutex<CancelRegistry>>,
    key: String,
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        if let Ok(mut reg) = self.registry.lock() {
            reg.unregister(&self.key);
        }
    }
}

/// Serve the MCP JSON-RPC 2.0 protocol over standard input and standard output.
pub fn serve_mcp_stdio(workspace: &Path) -> Result<()> {
    serve_mcp_io(
        workspace,
        BufReader::new(io::stdin()),
        BufWriter::new(io::stdout()),
    )
}

/// Serve newline-delimited JSON-RPC 2.0 MCP frames over arbitrary `BufRead` / `Write`
/// streams (enabling deterministic in-process roundtrip and cancellation unit tests).
pub fn serve_mcp_io<R, W>(workspace: &Path, reader: R, writer: W) -> Result<()>
where
    R: BufRead + Send + 'static,
    W: Write + Send + 'static,
{
    let shared_writer: Arc<Mutex<Box<dyn Write + Send>>> = Arc::new(Mutex::new(Box::new(writer)));
    let cancel_registry = Arc::new(Mutex::new(CancelRegistry::default()));
    let (tx, rx) = mpsc::channel::<Value>();

    // Fix 5E: dedicated stdin reader thread intercepts `notifications/cancelled` immediately
    // without waiting for a blocking `dream_eval` call on the dispatcher thread.
    let reader_writer = Arc::clone(&shared_writer);
    let reader_cancels = Arc::clone(&cancel_registry);
    let reader_handle = thread::spawn(move || {
        for line_res in reader.lines() {
            let Ok(line) = line_res else {
                break;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let msg: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(err) => {
                    let _ = write_jsonrpc_frame(
                        &reader_writer,
                        &jsonrpc_error(Value::Null, -32700, &format!("Parse error: {err}")),
                    );
                    continue;
                }
            };

            let method = msg.get("method").and_then(Value::as_str);
            if matches!(
                method,
                Some("notifications/cancelled" | "$/cancelRequest" | "notifications/cancel")
            ) {
                let req_id = msg.get("params").and_then(|p| {
                    p.get("requestId")
                        .or_else(|| p.get("request_id"))
                        .or_else(|| p.get("id"))
                });
                if let Ok(mut reg) = reader_cancels.lock() {
                    if let Some(id_val) = req_id.filter(|v| !v.is_null()) {
                        let key = canonical_id_key(id_val);
                        reg.cancel(&key);
                    } else {
                        reg.cancel_all();
                    }
                }
                continue;
            }
            if method == Some("notifications/initialized") {
                continue;
            }
            if tx.send(msg).is_err() {
                break;
            }
        }
    });

    for msg in rx {
        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(Value::as_str);

        // Notifications (no `id`) must never elicit a JSON-RPC response frame.
        let Some(req_id) = id else {
            continue;
        };

        let Some(method_name) = method else {
            write_jsonrpc_frame(
                &shared_writer,
                &jsonrpc_error(req_id, -32600, "Invalid Request: missing method"),
            )?;
            continue;
        };

        let response = match method_name {
            "initialize" => handle_initialize(req_id, msg.get("params")),
            "ping" => jsonrpc_result(req_id, json!({})),
            "tools/list" => jsonrpc_result(req_id, json!({ "tools": tool_definitions() })),
            "tools/call" => handle_tools_call(
                workspace,
                req_id,
                msg.get("params"),
                &cancel_registry,
                &shared_writer,
            ),
            other => jsonrpc_error(req_id, -32601, &format!("Method not found: {other}")),
        };

        write_jsonrpc_frame(&shared_writer, &response)?;
    }

    let _ = reader_handle.join();
    Ok(())
}

/// Handle MCP `initialize`, echoing supported protocol versions (`2025-03-26` or `2024-11-05`).
fn handle_initialize(id: Value, params: Option<&Value>) -> Value {
    let requested = params
        .and_then(|p| p.get("protocolVersion"))
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_PROTOCOL_VERSION);
    let negotiated = if SUPPORTED_PROTOCOL_VERSIONS.contains(&requested) {
        requested
    } else {
        DEFAULT_PROTOCOL_VERSION
    };
    jsonrpc_result(
        id,
        json!({
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": {
                    "listChanged": false
                }
            },
            "serverInfo": {
                "name": "dream-rsi",
                "version": env!("CARGO_PKG_VERSION")
            }
        }),
    )
}

/// Dispatch `tools/call` across the 5 Dream-RSI tools with cooperative cancellation
/// and optional `notifications/progress` streaming.
fn handle_tools_call(
    workspace: &Path,
    req_id: Value,
    params: Option<&Value>,
    cancel_registry: &Arc<Mutex<CancelRegistry>>,
    shared_writer: &Arc<Mutex<Box<dyn Write + Send>>>,
) -> Value {
    let Some(params_obj) = params.and_then(Value::as_object) else {
        return jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object");
    };
    let Some(tool_name) = params_obj.get("name").and_then(Value::as_str) else {
        return jsonrpc_error(req_id, -32602, "Invalid params: missing tool `name`");
    };
    let arguments = params_obj
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let progress_token = params_obj
        .get("_meta")
        .and_then(|m| m.get("progressToken"))
        .cloned();

    let id_key = canonical_id_key(&req_id);
    let cancel_flag = {
        let mut reg = cancel_registry
            .lock()
            .expect("cancel registry mutex poisoned");
        reg.register(id_key.clone())
    };
    let _active_guard = ActiveRequestGuard {
        registry: Arc::clone(cancel_registry),
        key: id_key,
    };

    let result = match tool_name {
        "dream_next" => call_dream_next(workspace, &arguments),
        "dream_show" => call_dream_show(workspace, &arguments),
        "dream_admit" => call_dream_admit(workspace, &arguments),
        "dream_eval" => call_dream_eval(
            workspace,
            &arguments,
            &cancel_flag,
            progress_token.as_ref(),
            shared_writer,
        ),
        "dream_crossover" => call_dream_crossover(workspace, &arguments),
        other => {
            return jsonrpc_error(req_id, -32602, &format!("Unknown tool: {other}"));
        }
    };

    jsonrpc_result(req_id, result)
}

/// MCP Tool 1: `dream_next` — assign parent/role and return bounded anti-anchored brief.
fn call_dream_next(workspace: &Path, args: &Value) -> Value {
    let round = args
        .get("round")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    let checkout = args
        .get("checkout")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let seed = args.get("seed").and_then(Value::as_u64).unwrap_or(42);

    match next_assignment(workspace, round, checkout, seed) {
        Ok(report) => tool_result_json(
            false,
            format!(
                "{}\n\n{}",
                report.brief_markdown,
                serde_json::to_string_pretty(&report).unwrap_or_default()
            ),
            serde_json::to_value(&report).unwrap_or(Value::Null),
        ),
        Err(err) => tool_error(format!("dream_next failed: {err:#}")),
    }
}

/// MCP Tool 2: `dream_show` — inspect one candidate's lineage and raw evaluations.
fn call_dream_show(workspace: &Path, args: &Value) -> Value {
    let Some(candidate_id) = args
        .get("candidate_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return tool_error("dream_show requires non-empty `candidate_id`".to_string());
    };

    let (_ws_root, state_dir, cfg) = match load_config(workspace) {
        Ok(loaded) => loaded,
        Err(err) => return tool_error(format!("dream_show failed: {err:#}")),
    };
    let records = match load_ledger_if_present(&cfg.ledger_path(&state_dir)) {
        Ok(r) => r,
        Err(err) => return tool_error(format!("dream_show failed to load ledger: {err:#}")),
    };

    let Some(candidate) = records.iter().find(|r| r.candidate_id == candidate_id) else {
        return tool_error(format!("candidate `{candidate_id}` not found in ledger"));
    };
    let parent = candidate
        .parent_id
        .as_deref()
        .and_then(|pid| records.iter().find(|r| r.candidate_id == pid));
    let children: Vec<_> = records
        .iter()
        .filter(|r| r.parent_id.as_deref() == Some(candidate_id))
        .collect();

    let payload = json!({
        "candidate": candidate,
        "parent": parent,
        "children": children,
    });
    tool_result_json(
        false,
        serde_json::to_string_pretty(&payload).unwrap_or_default(),
        payload,
    )
}

/// MCP Tool 3: `dream_admit` — dry-run Lexical + Baker-Winnowing diff & nogood pre-check.
fn call_dream_admit(workspace: &Path, args: &Value) -> Value {
    let Some(name) = args
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return tool_error("dream_admit requires non-empty `name`".to_string());
    };

    let (ws_root, state_dir, cfg) = match load_config(workspace) {
        Ok(loaded) => loaded,
        Err(err) => return tool_error(format!("dream_admit failed: {err:#}")),
    };
    let exec_dir = resolve_exec_dir(workspace, &ws_root, &state_dir);
    let records = match load_ledger_if_present(&cfg.ledger_path(&state_dir)) {
        Ok(r) => r,
        Err(err) => return tool_error(format!("dream_admit failed to load ledger: {err:#}")),
    };

    let (patch, base_hash) = match args.get("patch").and_then(Value::as_str) {
        Some(explicit_patch) => (explicit_patch.to_string(), cfg.baseline_rev.clone()),
        None => match capture_workspace_patch(&exec_dir, &state_dir, &cfg) {
            Ok(p) => p,
            Err(err) => return tool_error(format!("dream_admit failed to capture diff: {err:#}")),
        },
    };

    let diff_sketch = extract_diff_sketch(&patch, base_hash.as_deref());
    let patch_sha = diff_sketch.patch_sha256.clone();
    let artifact_hash = (!patch.is_empty()).then(|| format!("sha256:{patch_sha}"));

    let latest_round = records
        .iter()
        .filter(|r| r.task_id == cfg.task_id && r.world_id == cfg.world_id)
        .map(|r| r.round)
        .max()
        .unwrap_or(0);
    let round = args
        .get("round")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or_else(|| latest_round.saturating_add(1).max(1));
    let ordinal = records
        .iter()
        .filter(|r| r.task_id == cfg.task_id && r.world_id == cfg.world_id && r.round == round)
        .count() as u32;

    let origin = parse_origin_arg(args.get("origin"));
    let signature = args
        .get("signature")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(name)
        .to_string();

    let intake = CandidateIntake {
        candidate_id: args
            .get("candidate_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        task_id: cfg.task_id.clone(),
        world_id: cfg.world_id.clone(),
        round,
        day_index: args.get("day_index").and_then(Value::as_i64),
        ordinal,
        name: name.to_string(),
        parent_id: args
            .get("parent_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        route_family_id: args
            .get("route_family_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        origin,
        mechanism: MechanismRecord {
            signature: Some(signature),
            description: args
                .get("description")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            intervention_point: args
                .get("intervention_point")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            causal_chain: args
                .get("causal_chain")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            core_operator: args
                .get("core_operator")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            target_bottleneck: args
                .get("target_bottleneck")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            assumptions: string_vec_arg(args.get("assumptions")),
            tags: string_vec_arg(args.get("tags")),
            provenance: MechanismProvenance::Explicit,
        },
        artifact_hash,
        source: Some("mcp_dream_admit".to_string()),
        diff_sketch: (!patch.is_empty()).then_some(diff_sketch),
    };

    let policy = AdmissionPolicy {
        near_threshold: args
            .get("near_threshold")
            .and_then(Value::as_f64)
            .unwrap_or(0.65),
        strict_near: args
            .get("strict_near")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    };

    let mut decision = decide_admission(&records, &intake, &policy);
    if let Ok(leases) = list_active_leases(&state_dir) {
        let own_token = args.get("lease_token").and_then(Value::as_str);
        let is_new_origin = matches!(origin, Origin::New | Origin::Combination | Origin::Unknown);
        for lease in leases {
            if lease.committed_candidate_id.is_some()
                || own_token.is_some_and(|t| t == lease.lease_token)
            {
                continue;
            }
            if !patch.is_empty() && lease.patch_sha256.as_deref() == Some(patch_sha.as_str()) {
                decision.status = AdmissionStatus::Reject;
                decision.reasons.push(format!(
                    "in_flight_sibling_patch_collision:slot={}",
                    lease.slot
                ));
            } else if is_new_origin
                && decision.normalized_signature.is_some()
                && lease.signature.as_deref().and_then(normalize_text)
                    == decision.normalized_signature
            {
                decision.status = AdmissionStatus::Reject;
                decision.reasons.push(format!(
                    "in_flight_sibling_signature_collision:slot={}",
                    lease.slot
                ));
            }
        }
    }

    let is_err = decision.status == AdmissionStatus::Reject;
    let payload = serde_json::to_value(&decision).unwrap_or(Value::Null);
    tool_result_json(
        is_err,
        serde_json::to_string_pretty(&payload).unwrap_or_default(),
        payload,
    )
}

/// MCP Tool 4: `dream_eval` — run full transactional evaluation with cooperative cancel
/// and per-seed `notifications/progress` frames when `_meta.progressToken` is present.
fn call_dream_eval(
    workspace: &Path,
    args: &Value,
    cancel_flag: &Arc<AtomicBool>,
    progress_token: Option<&Value>,
    shared_writer: &Arc<Mutex<Box<dyn Write + Send>>>,
) -> Value {
    let Some(name) = args
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return tool_error("dream_eval requires non-empty `name`".to_string());
    };

    let usage: Option<TokenUsage> = args
        .get("usage")
        .and_then(|u| serde_json::from_value(u.clone()).ok());

    let req = EvalRequest {
        name: name.to_string(),
        signature: args
            .get("signature")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        description: args
            .get("description")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        core_operator: args
            .get("core_operator")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        intervention_point: args
            .get("intervention_point")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        causal_chain: args
            .get("causal_chain")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        target_bottleneck: args
            .get("target_bottleneck")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        assumptions: string_vec_arg(args.get("assumptions")),
        tags: string_vec_arg(args.get("tags")),
        origin: parse_origin_arg(args.get("origin")),
        parent_id: args
            .get("parent_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        route_family_id: args
            .get("route_family_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        inspiration_ids: string_vec_arg(args.get("inspiration_ids")),
        round: args
            .get("round")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok()),
        day_index: args.get("day_index").and_then(Value::as_i64),
        candidate_id: args
            .get("candidate_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        actor: args
            .get("actor")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        source: Some("mcp_dream_eval".to_string()),
        lease_token: args
            .get("lease_token")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        slot: args.get("slot").and_then(Value::as_u64).map(|v| v as usize),
        selection_propensity: args.get("selection_propensity").and_then(Value::as_f64),
        niche_id: args
            .get("niche_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        near_threshold: args
            .get("near_threshold")
            .and_then(Value::as_f64)
            .unwrap_or(0.65),
        strict_near: args
            .get("strict_near")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        allow_review: args
            .get("allow_review")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        usage,
        seeds_override: args
            .get("seeds")
            .map(|v| string_vec_arg(Some(v)))
            .filter(|v| !v.is_empty()),
    };

    let progress_cb_storage = progress_token.cloned().map(|token| {
        let writer = Arc::clone(shared_writer);
        move |done: usize, total: usize, message: &str| {
            let note = json!({
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {
                    "progressToken": token,
                    "progress": done,
                    "total": total,
                    "message": message,
                }
            });
            let _ = write_jsonrpc_frame(&writer, &note);
        }
    });
    let progress_cb: Option<ProgressCallback<'_>> = progress_cb_storage
        .as_ref()
        .map(|cb| cb as ProgressCallback<'_>);

    match eval_workspace(workspace, req, Some(cancel_flag), progress_cb) {
        Ok(receipt) => {
            let is_err = receipt.status != EvalStatus::Committed;
            let payload = serde_json::to_value(&receipt).unwrap_or(Value::Null);
            tool_result_json(
                is_err,
                serde_json::to_string_pretty(&payload).unwrap_or_default(),
                payload,
            )
        }
        Err(err) => tool_error(format!("dream_eval failed: {err:#}")),
    }
}

/// MCP Tool 5: `dream_crossover` — rank orthogonal `G_splice` / `G_dispatch` crossover pairs.
fn call_dream_crossover(workspace: &Path, args: &Value) -> Value {
    let (_ws_root, state_dir, cfg) = match load_config(workspace) {
        Ok(loaded) => loaded,
        Err(err) => return tool_error(format!("dream_crossover failed: {err:#}")),
    };
    let records = match load_ledger_if_present(&cfg.ledger_path(&state_dir)) {
        Ok(r) => r,
        Err(err) => return tool_error(format!("dream_crossover failed to load ledger: {err:#}")),
    };
    let noise = load_noise_if_present(&cfg.noise_model_path(&state_dir))
        .ok()
        .flatten();

    let task_filter = args
        .get("task_id")
        .and_then(Value::as_str)
        .or(Some(cfg.task_id.as_str()));
    let min_gain = args
        .get("min_gain")
        .and_then(Value::as_f64)
        .unwrap_or(cfg.min_gain);
    let top_k = args
        .get("top_k")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(5);

    let mut patches_by_hash = BTreeMap::new();
    for record in &records {
        if let Some(sketch) = &record.diff_sketch {
            if !sketch.patch_sha256.is_empty()
                && !patches_by_hash.contains_key(&sketch.patch_sha256)
            {
                if let Ok(Some(bytes)) = get_cas_object(&state_dir, &sketch.patch_sha256, "patch") {
                    if let Ok(text) = String::from_utf8(bytes) {
                        patches_by_hash.insert(sketch.patch_sha256.clone(), text);
                    }
                }
            }
        }
    }

    let report = discover_crossovers(
        &records,
        &patches_by_hash,
        task_filter,
        min_gain,
        noise.as_ref(),
        top_k,
    );
    let payload = serde_json::to_value(&report).unwrap_or(Value::Null);
    tool_result_json(
        false,
        serde_json::to_string_pretty(&payload).unwrap_or_default(),
        payload,
    )
}

/// JSON Schema definitions advertised by `tools/list`.
fn tool_definitions() -> Value {
    json!([
        {
            "name": "dream_next",
            "description": "Select the next parent/role via NicheArchive + allocate_parents and return a bounded <4 KB anti-anchored brief.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "round": { "type": "integer", "minimum": 1 },
                    "checkout": { "type": "boolean", "default": false },
                    "seed": { "type": "integer", "default": 42 }
                }
            }
        },
        {
            "name": "dream_show",
            "description": "Retrieve one candidate's lineage (parent, direct children) and raw evaluations from the ledger.",
            "inputSchema": {
                "type": "object",
                "required": ["candidate_id"],
                "properties": {
                    "candidate_id": { "type": "string" }
                }
            }
        },
        {
            "name": "dream_admit",
            "description": "Dry-run the pre-execution Lexical + Baker-Winnowing structural diff & failure-nogood gate on the current workspace diff or an explicit patch.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string" },
                    "signature": { "type": "string" },
                    "description": { "type": "string" },
                    "core_operator": { "type": "string" },
                    "intervention_point": { "type": "string" },
                    "origin": { "type": "string", "enum": ["new", "refine", "repair", "combination", "unknown"] },
                    "parent_id": { "type": "string" },
                    "route_family_id": { "type": "string" },
                    "round": { "type": "integer", "minimum": 1 },
                    "patch": { "type": "string" },
                    "near_threshold": { "type": "number", "default": 0.65 },
                    "strict_near": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "dream_eval",
            "description": "Execute transactional anti-tamper check, diff-sketch admission gate, build, interference-free AB-BA benchmarking with VA-SPRT early stop, and atomic hash-chain commit.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string" },
                    "signature": { "type": "string" },
                    "description": { "type": "string" },
                    "core_operator": { "type": "string" },
                    "intervention_point": { "type": "string" },
                    "causal_chain": { "type": "string" },
                    "target_bottleneck": { "type": "string" },
                    "origin": { "type": "string", "enum": ["new", "refine", "repair", "combination", "unknown"] },
                    "parent_id": { "type": "string" },
                    "route_family_id": { "type": "string" },
                    "round": { "type": "integer", "minimum": 1 },
                    "allow_review": { "type": "boolean", "default": false },
                    "strict_near": { "type": "boolean", "default": false },
                    "near_threshold": { "type": "number", "default": 0.65 },
                    "seeds": { "type": "array", "items": { "type": "string" } }
                }
            }
        },
        {
            "name": "dream_crossover",
            "description": "Discover structurally orthogonal crossover pairs (mechanical G_splice vs regime-gated G_dispatch) from historical CAS patches.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": { "type": "string" },
                    "min_gain": { "type": "number" },
                    "top_k": { "type": "integer", "minimum": 1, "default": 5 }
                }
            }
        }
    ])
}

/// Write exactly one single-line newline-delimited JSON-RPC frame and flush immediately.
fn write_jsonrpc_frame(writer: &Arc<Mutex<Box<dyn Write + Send>>>, frame: &Value) -> Result<()> {
    let serialized = serde_json::to_string(frame)?;
    let mut guard = writer.lock().expect("MCP writer mutex poisoned");
    guard.write_all(serialized.as_bytes())?;
    guard.write_all(b"\n")?;
    guard.flush()?;
    Ok(())
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i32, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message,
        }
    })
}

fn tool_result_json(is_error: bool, text: String, structured: Value) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": text,
            }
        ],
        "structuredContent": structured,
        "isError": is_error,
    })
}

fn tool_error(message: String) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": message,
            }
        ],
        "isError": true,
    })
}

fn canonical_id_key(id: &Value) -> String {
    match id {
        Value::String(s) => s.trim().to_string(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

fn parse_origin_arg(val: Option<&Value>) -> Origin {
    match val
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("refine") => Origin::Refine,
        Some("repair") => Origin::Repair,
        Some("combination") => Origin::Combination,
        Some("unknown") => Origin::Unknown,
        _ => Origin::New,
    }
}

fn string_vec_arg(val: Option<&Value>) -> Vec<String> {
    val.and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::{init_workspace, HarnessConfig, InitTarget};
    use std::fs;
    use std::io::Cursor;
    use tempfile::TempDir;

    /// In-memory `Write` sink backed by a shared `Vec<u8>` so tests can inspect
    /// written JSON-RPC frames after `serve_mcp_io` completes.
    #[derive(Clone, Default)]
    struct SharedBuf {
        inner: Arc<Mutex<Vec<u8>>>,
    }

    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.inner.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Blocking `BufRead` backed by an `mpsc` channel of lines so cancellation tests
    /// can inject `notifications/cancelled` while `dream_eval` is mid-flight.
    struct ChannelLineReader {
        rx: mpsc::Receiver<String>,
        buf: Vec<u8>,
        pos: usize,
    }

    impl ChannelLineReader {
        fn new(rx: mpsc::Receiver<String>) -> Self {
            Self {
                rx,
                buf: Vec::new(),
                pos: 0,
            }
        }
    }

    impl io::Read for ChannelLineReader {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            let avail = self.fill_buf()?;
            if avail.is_empty() {
                return Ok(0);
            }
            let n = avail.len().min(out.len());
            out[..n].copy_from_slice(&avail[..n]);
            self.consume(n);
            Ok(n)
        }
    }

    impl BufRead for ChannelLineReader {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            if self.pos >= self.buf.len() {
                match self.rx.recv() {
                    Ok(mut line) => {
                        if !line.ends_with('\n') {
                            line.push('\n');
                        }
                        self.buf = line.into_bytes();
                        self.pos = 0;
                    }
                    Err(_) => {
                        self.buf.clear();
                        self.pos = 0;
                    }
                }
            }
            Ok(&self.buf[self.pos..])
        }

        fn consume(&mut self, amt: usize) {
            self.pos = (self.pos + amt).min(self.buf.len());
        }
    }

    fn setup_no_git_workspace(eval_script: &str) -> TempDir {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("scripts")).unwrap();
        fs::write(root.join("src/main.rs"), b"fn main() { let x = 1; }\n").unwrap();
        let bench = root.join("scripts/bench.sh");
        fs::write(&bench, eval_script).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&bench, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let cfg = HarnessConfig {
            task_id: "mcp-task".to_string(),
            world_id: "world-1".to_string(),
            evaluator_cmd: "{sealed_evaluator} {seed}".to_string(),
            evaluator_entrypoint: Some("scripts/bench.sh".to_string()),
            protected_paths: vec!["scripts/bench.sh".to_string()],
            seeds: vec!["s0".to_string(), "s1".to_string()],
            no_git: true,
            ..HarnessConfig::default()
        };
        init_workspace(root, cfg, &[InitTarget::Standalone]).unwrap();
        tmp
    }

    #[test]
    fn mcp_io_roundtrip_initialize_ping_list_next_admit_eval_and_strict_framing() {
        let tmp = setup_no_git_workspace(
            "#!/bin/sh\nprintf '{\"delta\": 6.5, \"case_deltas\": [6.4, 6.6, 6.5, 6.5]}\\n'\n",
        );
        let root = tmp.path();

        // Make a workspace edit before calling dream_admit / dream_eval.
        fs::write(root.join("src/main.rs"), b"fn main() { let x = 42; }\n").unwrap();

        let requests = [
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }),
            json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "ping"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/list"
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "dream_next",
                    "arguments": { "seed": 9 }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "dream_admit",
                    "arguments": {
                        "name": "fast-const-42",
                        "signature": "fast-const-42"
                    }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "dream_eval",
                    "arguments": {
                        "name": "fast-const-42",
                        "signature": "fast-const-42",
                        "core_operator": "const-fold"
                    },
                    "_meta": { "progressToken": "tok-eval-6" }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "dream_crossover",
                    "arguments": { "top_k": 3 }
                }
            }),
        ];

        let mut input = String::new();
        for req in &requests {
            input.push_str(&serde_json::to_string(req).unwrap());
            input.push('\n');
        }

        let sink = SharedBuf::default();
        serve_mcp_io(root, Cursor::new(input.into_bytes()), sink.clone()).unwrap();

        let raw_output = String::from_utf8(sink.inner.lock().unwrap().clone()).unwrap();
        assert!(
            !raw_output.contains("Content-Length:"),
            "MCP stdio framing must be strict newline-delimited JSON without Content-Length headers"
        );

        let frames: Vec<Value> = raw_output
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| {
                serde_json::from_str::<Value>(l).expect("each line must be valid single-line JSON")
            })
            .collect();

        // Separate responses (with id) from progress notifications.
        let responses: BTreeMap<i64, Value> = frames
            .iter()
            .filter_map(|f| {
                f.get("id")
                    .and_then(Value::as_i64)
                    .map(|id| (id, f.clone()))
            })
            .collect();
        let progress_notes: Vec<&Value> = frames
            .iter()
            .filter(|f| f.get("method").and_then(Value::as_str) == Some("notifications/progress"))
            .collect();

        // notifications/initialized must emit no response -> exact 7 responses for ids 1..=7.
        assert_eq!(responses.len(), 7, "frames={frames:?}");
        assert_eq!(
            responses[&1]["result"]["protocolVersion"],
            json!("2025-03-26")
        );
        assert_eq!(responses[&2]["result"], json!({}));

        let tools = responses[&3]["result"]["tools"].as_array().unwrap();
        let tool_names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(
            tool_names,
            vec![
                "dream_next",
                "dream_show",
                "dream_admit",
                "dream_eval",
                "dream_crossover"
            ]
        );

        // dream_next succeeded.
        assert_eq!(responses[&4]["result"]["isError"], json!(false));
        assert_eq!(
            responses[&4]["result"]["structuredContent"]["round"],
            json!(1)
        );

        // dream_admit allowed novel edit.
        assert_eq!(responses[&5]["result"]["isError"], json!(false));
        assert_eq!(
            responses[&5]["result"]["structuredContent"]["status"],
            json!("allow")
        );

        // dream_eval committed and emitted at least one progress notification.
        assert_eq!(responses[&6]["result"]["isError"], json!(false));
        assert_eq!(
            responses[&6]["result"]["structuredContent"]["status"],
            json!("committed")
        );
        let committed_id = responses[&6]["result"]["structuredContent"]["candidate_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            !progress_notes.is_empty(),
            "expected notifications/progress when _meta.progressToken is set"
        );
        assert_eq!(
            progress_notes[0]["params"]["progressToken"],
            json!("tok-eval-6")
        );

        // dream_crossover ran cleanly.
        assert_eq!(responses[&7]["result"]["isError"], json!(false));

        // Follow-up dream_show call inspects the committed candidate cleanly.
        let show_req = format!(
            "{}\n",
            serde_json::to_string(&json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "dream_show",
                    "arguments": { "candidate_id": committed_id }
                }
            }))
            .unwrap()
        );
        let show_sink = SharedBuf::default();
        serve_mcp_io(root, Cursor::new(show_req.into_bytes()), show_sink.clone()).unwrap();
        let show_raw = String::from_utf8(show_sink.inner.lock().unwrap().clone()).unwrap();
        let show_frame: Value = serde_json::from_str(show_raw.trim()).unwrap();
        assert_eq!(show_frame["id"], json!(8));
        assert_eq!(show_frame["result"]["isError"], json!(false));
        assert_eq!(
            show_frame["result"]["structuredContent"]["candidate"]["name"],
            json!("fast-const-42")
        );
    }

    #[test]
    fn mcp_notifications_cancelled_terminates_in_flight_dream_eval() {
        // Slow evaluator spawning a nested grandchild subshell (`sh -c "sleep 20"`) that
        // keeps stdout/stderr pipes open unless the entire process group is killed.
        let tmp = setup_no_git_workspace("#!/bin/sh\nsh -c 'sleep 20' &\nwait\necho 5.0\n");
        let root = tmp.path().to_path_buf();
        fs::write(root.join("src/main.rs"), b"fn main() { let x = 99; }\n").unwrap();

        let (tx, rx) = mpsc::channel::<String>();
        let sink = SharedBuf::default();
        let sink_for_server = sink.clone();
        let root_for_server = root.clone();

        let server = thread::spawn(move || {
            serve_mcp_io(
                &root_for_server,
                ChannelLineReader::new(rx),
                sink_for_server,
            )
            .unwrap();
        });

        let start = std::time::Instant::now();
        // Use numeric JSON-RPC id (42) and cancel via string "42" to verify canonical normalization.
        tx.send(
            serde_json::to_string(&json!({
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": {
                    "name": "dream_eval",
                    "arguments": {
                        "name": "slow-bench",
                        "signature": "slow-bench"
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        // Give the evaluator + grandchild a moment to spawn, then send notifications/cancelled!
        thread::sleep(std::time::Duration::from_millis(120));
        tx.send(
            serde_json::to_string(&json!({
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {
                    "requestId": "42",
                    "reason": "user aborted"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        drop(tx);

        server.join().unwrap();
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "cancelled dream_eval should abort promptly (<2s), took {elapsed:?}"
        );

        let raw = String::from_utf8(sink.inner.lock().unwrap().clone()).unwrap();
        let frames: Vec<Value> = raw
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .collect();
        assert_eq!(frames.len(), 1, "frames={frames:?}");
        assert_eq!(frames[0]["id"], json!(42));
        assert_eq!(frames[0]["result"]["isError"], json!(true));
        assert_eq!(
            frames[0]["result"]["structuredContent"]["status"],
            json!("cancelled")
        );
    }
}
