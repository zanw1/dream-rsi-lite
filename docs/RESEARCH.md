# Research Notes

These notes record the engineering rationale behind `dream-rsi-lite` and primary-source verification against upstream Dream-RSI.

## Official Dream-RSI Verification (ICLR 2027)

Primary sources inspected directly:

- Repository: `google-research/dream-rsi` (Apache-2.0) — `dream_rsi/env/trace_env.py`, `dream_rsi/policy/api.py`, `dream_rsi/policy/grid_planning.py`, `dream_rsi/learning/heuristic_search/eval.py`, `dream_rsi/learning/directions/context.py`, `dream_rsi/prompts/explore.txt`, `dream_rsi/prompts/heuristic_proposer.txt`.
- Paper: `zhengkid/Dream-RSI/papers/Dream-RSI.pdf` (arXiv:2609.14858, *Dream-RSI: Recursive Self-Improvement through Evolving Worlds*).

Key verified facts:

- **Offline dreaming objective (Eq. 1 & `eval.py`)**: Balances normalized attainment-vs-budget Pareto hypervolume AUC across a `beta` grid (`0, 0.25, 0.5, 0.75, 1.0`) minus worker-capped sequential-round penalty (`lambda = 0.05`).
- **Direction guidance ablation (Section 5.1 / Figure 5)**: Injecting abstracted semantic direction summaries and future candidate prescriptions (`GUIDANCE=1`) into exploration prompts **consistently underperformed** unguided exploration under both Recursive Fixed Exploration and Dream-RSI on ConvDiv, because strong semantic inductive bias over-constrains parallel search diversity.
- **Exploration behavior evolution (Section 5.2 / Figure 6)**: Learned policies conserve compute when progress rises (e.g., 110 → 50 evaluated attempts on ConvDiv) and widen again during plateaus (back up to 86–92).
- **Gaps relative to single-problem multi-day optimization**: Upstream assumes single-shot deterministic/scalar scoring (no replicate variance, CI, or drift check), enforces full-history reading in `explore.txt`, relies on prompt-level deduplication, supports Gemini/Claude/Codex (no `pi` adapter), and downloads SimpleTES math/Lasso tasks under AGPL-3.0 (not bundled here).

Decision: adopt history-as-replay-simulator, `plan_grid`-style next-round planning (`dream`), and dynamic batching with repair protection, while **rejecting prescriptive semantic guidance** in `brief` and adding statistical noise-band triage, CJK-aware deduplication, drift checks, and strict prefix-only isolation (no `submitted` leakage).

## Deduplication & CJK Tokenization

- Jaccard/MinHash estimate set resemblance, not mechanism equivalence ([Broder 1997](https://www.cs.princeton.edu/courses/archive/spr05/cos598E/bib/broder97resemblance.pdf)).
- SimHash estimates cosine similarity for selected features; its usual web-scale parameters are empirical ([Charikar 2002](https://www.cs.princeton.edu/courses/archive/spr04/cos598B/bib/CharikarEstim.pdf), [Manku et al. 2007](https://www2007.org/papers/paper215.pdf)).
- Token clone detection cannot establish general functional equivalence ([SourcererCC](https://doi.org/10.1145/2884781.2884807)).
- Embedding duplicate removal is validated at corpus level, not as a per-pair mechanism verifier ([SemDeDup](https://arxiv.org/abs/2303.09540)).
- Parameterized matching via `p-strings` isolates structural token skeletons from identifier renames (Baker 1996, *Parameterized Pattern Matching: Algorithms and Applications*, JCSS 52(1):28–42).
- Robust Winnowing provides local substring fingerprinting with guaranteed match detection and bounded density for code-clone sketches (Schleimer, Wilkerson, & Aiken, SIGMOD 2003, *Winnowing: Local Algorithms for Document Fingerprinting*).
- Formal 3-way merge semantics (`diff3`) characterize conflict-free structural crossover over a shared base artifact (Khanna, Kunal, & Pierce, FSTTCS 2007, *A Formal Investigation of Diff3*).
- Content hashes provide deterministic identity only ([BLAKE3](https://github.com/BLAKE3-team/BLAKE3)).

Decision: only same-world artifact identity or an explicit mechanism signature can auto-reject. Lexical tokens combine alphanumeric words with adjacent CJK bigrams to recall unspaced Chinese near-duplicates for `review`; `--strict-near` remains opt-in.

## Statistical Evidence

- Seed and run variance must be measured ([Bouthillier et al.](https://arxiv.org/abs/2103.03098)).
- Optional stopping needs confidence sequences or an alpha-spending correction ([Howard et al. 2021](https://arxiv.org/abs/1810.08240), [Johari et al.](https://arxiv.org/abs/1512.04922)).
- Variance-adaptive anytime-valid sequential t-tests (`VA-t-SPRT`) generalize optional stopping to unknown-variance Gaussian/paired differences via scale-invariant e-processes ([Pérez-Ortiz et al.](https://arxiv.org/abs/2208.07610), [Wang & Ramdas](https://arxiv.org/abs/2310.03722)).
- Permutation tests require exchangeable blocks ([Ojala & Garriga](https://jmlr.org/papers/v11/ojala10a.html)).
- Chronological validation must keep test observations after training ([TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)).
- Switchback/A-B evidence is needed for causal online claims; historical replay is diagnostic ([Bojinov et al.](https://arxiv.org/abs/2009.00163)).

Decision: confirmation uses exact two-sided Student-t quantiles (closed-form for `df=1,2`, regularized incomplete beta for `df>=3`, normal limit for `df>=1000`) with planned-look Bonferroni adjustment. `triage` enforces `park` at the planned look cap to stop infinite noise-band re-probing. `dream` and `backtest` select on earlier worlds and evaluate later worlds, with within-world delta/submitted permutation and Holm-adjusted p-values.

## Drift and Cost

- ADWIN, Tabular CUSUM, and exact-variance EWMA motivate sequential change-point detection under drift ([ADWIN](https://epubs.siam.org/doi/10.1137/1.9781611972771.42), [CUSUM](https://doi.org/10.1093/biomet/41.1-2.100), [Lucas & Saccucci 1990](https://doi.org/10.1080/00401706.1990.10484583)).
- Token metrics are cost proxies with distinct input/cache/output/reasoning semantics ([OpenTelemetry GenAI](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-token-metrics.md)).

Decision: repeated measurements of frozen artifacts/mechanisms are compared across time; detected shifts recommend a new world. Cost preserves raw usage plus explicit weights, price-table identity, unit scale, and a complete-usage gate.

## Memory and Provenance

- JSONL is an interchange format, not a transaction log ([JSON Lines](https://jsonlines.org/)).
- SQLite supplies transactions and one-writer semantics ([atomic commit](https://www.sqlite.org/atomiccommit.html), [WAL](https://www.sqlite.org/wal.html)).
- Event sourcing and content-addressed objects support audit and deterministic references ([AWS](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/event-sourcing.html), [Git objects](https://git-scm.com/book/en/v2/Git-Internals-Git-Objects)).
- Bounded context plus external retrieval is supported by agent-memory research ([MemGPT](https://arxiv.org/abs/2310.08560), [Generative Agents](https://arxiv.org/abs/2304.03442), [Anthropic context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)).
- Provenance relationships are modeled by [W3C PROV-O](https://www.w3.org/TR/prov-o/).
- Quality-diversity archives and adaptive search balance breadth vs. depth across niches: CVT-MAP-Elites (Vassiliades, Chatzilygeroudis, & Mouret, IEEE TEVC 2018), ShinkaEvolve ([Lange et al. 2025](https://arxiv.org/abs/2509.19349)), and Adaptive Branching MCTS / AB-MCTS ([Inoue et al. 2025](https://arxiv.org/abs/2503.04412)).

Decision: the JSONL ledger is hash-chained and supports durable append; `brief` is a deterministic, digest-bound four-section factual projection with a hard byte cap; `show` is the on-demand evidence view.

## Deliberately Not Claimed

- The JSONL hash chain does not resist a local attacker who can rewrite the whole chain.
- The boolean `submitted` flag is not an external publication receipt.
- CJK bigram + word Jaccard is not an embedding, AST, or semantic equivalence detector.
- No online `pi` A/B or switchback result has been collected yet.
- Historical replay cannot validate a new prompt/context policy that changes which candidates are generated.
