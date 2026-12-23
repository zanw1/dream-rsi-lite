use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::model::LedgerRecord;

pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ChainStatus {
    Unhashed,
    Valid,
    Invalid,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ChainReport {
    pub status: ChainStatus,
    pub records: usize,
    pub hashed_records: usize,
    pub tip: Option<String>,
    pub errors: Vec<String>,
}

/// Rebuild sequence numbers and hashes for deterministic canonical import.
pub fn stamp_chain(records: &[LedgerRecord]) -> Result<Vec<LedgerRecord>> {
    let mut stamped = Vec::with_capacity(records.len());
    let mut previous = GENESIS_HASH.to_string();
    for (index, record) in records.iter().enumerate() {
        let mut next = record.clone();
        next.seq = Some(index as u64 + 1);
        next.prev_hash = Some(previous.clone());
        next.record_hash = None;
        next.record_hash = Some(compute_record_hash(&next)?);
        previous = next.record_hash.clone().expect("hash was just assigned");
        stamped.push(next);
    }
    Ok(stamped)
}

/// Verify an optional record hash chain without rewriting legacy exports.
pub fn verify_chain(records: &[LedgerRecord]) -> ChainReport {
    let hashed_records = records
        .iter()
        .filter(|record| {
            record.seq.is_some() || record.prev_hash.is_some() || record.record_hash.is_some()
        })
        .count();
    if hashed_records == 0 {
        return ChainReport {
            status: ChainStatus::Unhashed,
            records: records.len(),
            hashed_records,
            tip: None,
            errors: Vec::new(),
        };
    }
    if hashed_records != records.len() {
        return ChainReport {
            status: ChainStatus::Invalid,
            records: records.len(),
            hashed_records,
            tip: None,
            errors: vec!["mixed_hashed_and_unhashed_records".to_string()],
        };
    }

    let mut errors = Vec::new();
    let mut previous = GENESIS_HASH.to_string();
    let mut tip = None;
    for (index, record) in records.iter().enumerate() {
        let expected_seq = index as u64 + 1;
        if record.seq != Some(expected_seq) {
            errors.push(format!(
                "sequence_mismatch:at={} expected={} actual={:?}",
                record.candidate_id, expected_seq, record.seq
            ));
        }
        if record.prev_hash.as_deref() != Some(previous.as_str()) {
            errors.push(format!("prev_hash_mismatch:{}", record.candidate_id));
        }
        match compute_record_hash(record) {
            Ok(expected) if record.record_hash.as_deref() == Some(expected.as_str()) => {
                tip = Some(expected);
            }
            Ok(expected) => {
                errors.push(format!(
                    "record_hash_mismatch:{} expected={} actual={}",
                    record.candidate_id,
                    expected,
                    record.record_hash.as_deref().unwrap_or("null")
                ));
            }
            Err(error) => errors.push(format!("record_hash_error:{}:{error}", record.candidate_id)),
        }
        previous = record.record_hash.clone().unwrap_or_default();
    }

    ChainReport {
        status: if errors.is_empty() {
            ChainStatus::Valid
        } else {
            ChainStatus::Invalid
        },
        records: records.len(),
        hashed_records,
        tip,
        errors,
    }
}

/// Compute a deterministic digest for either a chained or an unhashed export.
pub fn ledger_digest(records: &[LedgerRecord]) -> Result<String> {
    let report = verify_chain(records);
    if report.status == ChainStatus::Valid {
        if let Some(tip) = report.tip {
            return Ok(tip);
        }
    }
    let bytes = serde_json::to_vec(records)?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

/// Hash one record with its current seq/prev fields and an empty hash slot.
pub fn compute_record_hash(record: &LedgerRecord) -> Result<String> {
    let mut canonical = record.clone();
    canonical.record_hash = None;
    let bytes = serde_json::to_vec(&canonical)?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

/// Assign the next chain position to a record before append.
pub fn append_to_chain(record: &mut LedgerRecord, records: &[LedgerRecord]) -> Result<()> {
    let report = verify_chain(records);
    let (seq, prev) = match report.status {
        ChainStatus::Unhashed if records.is_empty() => (1, GENESIS_HASH.to_string()),
        ChainStatus::Unhashed => {
            bail!("existing ledger is unhashed; import it once before append")
        }
        ChainStatus::Valid => (
            records.len() as u64 + 1,
            report.tip.unwrap_or_else(|| GENESIS_HASH.to_string()),
        ),
        ChainStatus::Invalid => bail!("existing ledger hash chain is invalid"),
    };
    record.seq = Some(seq);
    record.prev_hash = Some(prev);
    record.record_hash = None;
    record.record_hash = Some(compute_record_hash(record)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::current_test_record;

    #[test]
    fn stamped_chain_is_valid_and_detects_tampering() {
        let records = vec![current_test_record("a", "a"), current_test_record("b", "b")];
        let stamped = stamp_chain(&records).unwrap();
        assert_eq!(verify_chain(&stamped).status, ChainStatus::Valid);
        let mut tampered = stamped;
        tampered[0].name = "changed".to_string();
        assert_eq!(verify_chain(&tampered).status, ChainStatus::Invalid);
    }
}
