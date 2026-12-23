# Research Notes

These notes record why the v2 gates have their current shape. The full research memo lives in the session artifact directory; this file keeps the durable engineering rationale in the repository.

## Deduplication

- Jaccard/MinHash estimate set resemblance, not mechanism equivalence ([Broder 1997](https://www.cs.princeton.edu/courses/archive/spr05/cos598E/bib/broder97resemblance.pdf)).
- SimHash estimates cosine similarity for selected features; its usual web-scale parameters are empirical ([Charikar 2002](https://www.cs.princeton.edu/courses/archive/spr04/cos598B/bib/CharikarEstim.pdf), [Manku et al. 2007](https://www2007.org/papers/paper215.pdf)).
- Token clone detection cannot establish general functional equivalence ([SourcererCC](https://doi.org/10.1145/2884781.2884807)).
- Embedding duplicate removal is validated at corpus level, not as a per-pair mechanism verifier ([SemDeDup](https://arxiv.org/abs/2303.09540)).
- Content hashes provide deterministic identity only ([BLAKE3](https://github.com/BLAKE3-team/BLAKE3)).

Decision: only same-world artifact identity or an explicit mechanism signature can auto-reject. Token similarity creates `review`; `--strict-near` is an explicit opt-in for a locally calibrated hard-negative set.

## Statistical evidence

- Seed and run variance must be measured ([Bouthillier et al.](https://arxiv.org/abs/2103.03098)).
- Optional stopping needs confidence sequences or an alpha-spending correction ([Howard et al.](https://arxiv.org/abs/2103.08689), [Johari et al.](https://arxiv.org/abs/1512.04922)).
- Permutation tests require exchangeable blocks ([Ojala & Garriga](https://jmlr.org/papers/v11/ojala10a.html)).
- Chronological validation must keep test observations after training ([TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)).
- Switchback/A-B evidence is needed for causal online claims; historical replay is diagnostic ([Bojinov et al.](https://arxiv.org/abs/2009.00163)).

Decision: confirmation uses planned-look Bonferroni thresholds; `backtest` selects on earlier worlds and evaluates later worlds, with within-world delta/submitted permutation and Holm-adjusted p-values. Same-candidate seed repeats do not count as multiple independent days.

## Drift and cost

- ADWIN and CUSUM motivate time-window change detection ([ADWIN](https://epubs.siam.org/doi/10.1137/1.9781611972771.42), [CUSUM](https://doi.org/10.1093/biomet/41.1-2.100)).
- Token metrics are cost proxies with distinct input/cache/output/reasoning semantics ([OpenTelemetry GenAI](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-token-metrics.md)).

Decision: a frozen champion's repeated measurements are compared across time; detected shifts recommend a new world. Cost keeps raw usage plus explicit weights, price-table identity, unit scale, and a complete-usage gate. Wall time is not automatically added to overlapping GPU/token cost.

## Memory and provenance

- JSONL is an interchange format, not a transaction log ([JSON Lines](https://jsonlines.org/)).
- SQLite supplies transactions and one-writer semantics ([atomic commit](https://www.sqlite.org/atomiccommit.html), [WAL](https://www.sqlite.org/wal.html)).
- Event sourcing and content-addressed objects support audit and deterministic references ([AWS](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/event-sourcing.html), [Git objects](https://git-scm.com/book/en/v2/Git-Internals-Git-Objects)).
- Bounded context plus external retrieval is supported by agent-memory research ([MemGPT](https://arxiv.org/abs/2310.08560), [Generative Agents](https://arxiv.org/abs/2304.03442), [Anthropic context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)).
- Provenance relationships are modeled by [W3C PROV-O](https://www.w3.org/TR/prov-o/).

Decision: the current JSONL ledger is hash-chained and supports durable append; `brief` is a deterministic, digest-bound projection with a byte cap; `show` is the on-demand evidence view. A full SQLite/CAS store remains the next step for larger histories and multi-writer operation.

## Deliberately not claimed

- The JSONL hash chain does not resist a local attacker who can rewrite the whole chain.
- The boolean `submitted` flag is not an external publication receipt.
- Token Jaccard is not an embedding, AST, or semantic equivalence detector.
- No online pi A/B or switchback result has been collected yet.
- Historical replay cannot validate a new prompt/context policy that changes which candidates are generated.

