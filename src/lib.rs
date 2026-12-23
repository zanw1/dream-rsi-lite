//! Core data model, auditing, deduplication, noise calibration, and replay for
//! single-task exploration histories.

pub mod archive;
pub mod audit;
pub mod backfill;
pub mod backtest;
pub mod brief;
pub mod cas;
pub mod chain;
pub mod cost;
pub mod crossover;
pub mod dedup;
pub mod diff_sketch;
pub mod dream;
pub mod drift;
pub mod harness;
pub mod hook;
pub mod intake;
pub mod legacy;
pub mod mcp;
pub mod model;
pub mod replay;
pub mod stats;
pub mod triage;

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result};

use crate::chain::{verify_chain, ChainStatus};
use crate::legacy::convert_legacy_line;
use crate::model::LedgerRecord;

/// Load a JSONL ledger, auto-detecting each line as canonical v2 or legacy v1.
///
/// The detector is intentionally line-based so mixed migration files remain
/// inspectable instead of being silently reinterpreted.
pub fn load_ledger(path: &Path) -> Result<Vec<LedgerRecord>> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            anyhow::bail!(
                "ledger file `{}` does not exist yet.\n  - standalone empty ledger: `dream-rsi init --ledger {} --task <task_id>` (or append directly: `dream-rsi append {} <record.json>`)\n  - active workspace with evaluator: `dream-rsi init --task <task_id> --evaluator-cmd \"<cmd>\"`",
                path.display(),
                path.display(),
                path.display()
            );
        }
        Err(err) => {
            return Err(err).with_context(|| format!("open ledger {}", path.display()));
        }
    };
    let reader = BufReader::new(file);
    let mut records = Vec::new();

    for (index, line) in reader.lines().enumerate() {
        let line_no = index + 1;
        let line = line.with_context(|| format!("read line {line_no}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let value: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("parse JSON on line {line_no}"))?;
        let is_canonical = value
            .get("schema_version")
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|version| version >= 2);

        let record = if is_canonical {
            serde_json::from_value(value)
                .with_context(|| format!("parse canonical record on line {line_no}"))?
        } else {
            convert_legacy_line(&value, index as u32, line_no)
                .with_context(|| format!("convert legacy record on line {line_no}"))?
        };
        record
            .validate()
            .with_context(|| format!("validate record on line {line_no}"))?;
        records.push(record);
    }

    let chain = verify_chain(&records);
    if chain.status == ChainStatus::Invalid {
        anyhow::bail!("ledger hash chain is invalid: {}", chain.errors.join("; "));
    }

    Ok(records)
}
