# ClickHouse Loom Static Retrieval Adapter

[ClickHouse Loom](https://github.com/ClickHouse/loom) (Apache-2.0) is the
context plane for coding agents: memory, code, and docs linked on one
self-hosted server. Its code plane indexes repositories into a hybrid BM25,
semantic, and symbol-graph index exposed over HTTP (`POST /v1/code.search`)
and MCP (`code.search`, `code.symbol`, `code.callers`, `code.read`).

This page documents the static retrieval adapter in
`src/agent_retrieval_bench/loom_adapter.py`, following the
[reporting contract](reporting_contract.md). Discussion:
[issue #17](https://github.com/eyuansu62/agent-retrieval-bench/issues/17).

## What the adapter does

| Item | ClickHouse Loom static adapter |
| --- | --- |
| Source access | Released corpus only (`materialize` writes `kind=file` rows into a clean directory with no `.git` history and no resolving commit) |
| Candidates | `all_files`: every released file, including tests, documentation, and configuration. Any path outside the sample's released `all_files` set is dropped before cutoffs and counted in `dropped_paths_count`. |
| Query | `query_text_for_eval(sample)` (JSON with sorted keys of `sample["query"]`), clipped to Loom's 20,000-character `CodeSearchInput.query` wire limit when longer; every truncated query is flagged in `query_truncated`. |
| Excluded inputs | All sample fields other than `query` and the snapshot identity (`repo`, `base_commit`). |
| Ranking | `POST /v1/code.search` with `bodies="none"`, `fresh=true`, and `top_k=25`, paginated via `next_cursor` up to `--max-pages` (default 4 pages). Files keep the rank of their first unit. Supports leg ablations (`--legs hybrid|lexical|vector`) and zero-LLM query mode (`--llm-legs none`). |
| Scoring | Offline rescoring via `agent_retrieval_bench.baseline` (Recall@5/@10/@20, full-ranking MRR) and `agent_retrieval_bench.bcy_curve` (canonical BCY@4k/@8k/@16k/@32k over the first 20 distinct files using released `kind=file` text). |
| Failures | Errors and missing predictions stay in the primary denominator with score zero; valid-only means and `failed_sample_ids` are reported alongside. |
| Tuning | None. Default Loom retrieval settings are used without tuning on ARB samples. |

## Setup and indexing

### 1. Start a self-hosted ClickHouse Loom server

Follow the [ClickHouse Loom quickstart](https://github.com/ClickHouse/loom#quickstart)
to start a local Loom server (default HTTP endpoint `http://127.0.0.1:7971`).
Verify it is ready:

```bash
curl -fsS http://127.0.0.1:7971/v1/health
```

### 2. Download the pinned ARB dataset

Download the four positive releases at the pinned Hugging Face revision:

```bash
for release in v2_code2test v2_comment2context v2_trace2code v2_edit2ripple; do
  arb download-benchmark \
    --version "$release" \
    --revision 5901e1ee3aff048290db72edf9c63bc498b79ea3 \
    --local-dir /tmp/arb-data
done
```

### 3. Materialize released-corpus snapshots

Materialize each `(repo, base_commit)` snapshot from the released corpus
manifest into a clean workspace (no git history, no resolving commits) and
generate `namespace_map.json`:

```bash
python3 -m agent_retrieval_bench.loom_adapter materialize \
  --corpus-manifest /tmp/arb-data/corpus_manifest.jsonl \
  --samples \
    /tmp/arb-data/v2_code2test/samples.jsonl \
    /tmp/arb-data/v2_comment2context/samples.jsonl \
    /tmp/arb-data/v2_trace2code/samples.jsonl \
    /tmp/arb-data/v2_edit2ripple/samples.jsonl \
  --out-dir /tmp/arb-loom
```

### 4. Index each snapshot into ClickHouse Loom

Index each materialized snapshot into its mapped Loom namespace. Use
`--embed` for hybrid BM25 + semantic + symbol-graph retrieval, or omit
`--embed` for a lexical + symbol-graph baseline:

```bash
python3 - <<'PY'
import json, subprocess
from pathlib import Path

data = json.loads(Path("/tmp/arb-loom/namespace_map.json").read_text())
for entry in data["entries"]:
    subprocess.run(
        [
            "loom", "code", "backfill",
            "--namespace", entry["namespace"],
            "--repo", entry["workspace_dir"],
            "--embed",
        ],
        check=True,
    )
PY
```

Record total wall-clock indexing time, index size, hardware, and whether
snapshots were shared across samples with the same `(repo, base_commit)`
per the [reporting contract](reporting_contract.md#cost).

## Run static retrieval and rescore offline

Run static retrieval against the indexed Loom server and save per-sample
rankings to `predictions.jsonl`:

```bash
python3 -m agent_retrieval_bench.loom_adapter run \
  --base-url http://127.0.0.1:7971 \
  --token "$LOOM_TOKEN" \
  --namespace-map /tmp/arb-loom/namespace_map.json \
  --corpus-manifest /tmp/arb-data/corpus_manifest.jsonl \
  --samples \
    /tmp/arb-data/v2_code2test/samples.jsonl \
    /tmp/arb-data/v2_comment2context/samples.jsonl \
    /tmp/arb-data/v2_trace2code/samples.jsonl \
    /tmp/arb-data/v2_edit2ripple/samples.jsonl \
  --legs hybrid \
  --llm-legs none \
  --out /tmp/arb-loom/predictions.jsonl
```

Rescore the saved rankings offline without calling Loom:

```bash
python3 -m agent_retrieval_bench.loom_adapter evaluate \
  --corpus-manifest /tmp/arb-data/corpus_manifest.jsonl \
  --samples \
    /tmp/arb-data/v2_code2test/samples.jsonl \
    /tmp/arb-data/v2_comment2context/samples.jsonl \
    /tmp/arb-data/v2_trace2code/samples.jsonl \
    /tmp/arb-data/v2_edit2ripple/samples.jsonl \
  --predictions /tmp/arb-loom/predictions.jsonl \
  --out /tmp/arb-loom/results.json
```

Each saved line in `predictions.jsonl` follows the rescoring format:

```json
{"sample_id": "<released id>", "task_type": "trace2code", "repo": "owner/repo", "base_commit": "<40-char SHA>", "status": "ok", "ranked_files": ["src/first.py", "tests/test_first.py"]}
```

## Community results status

This adapter and setup guide cover the reproducible static retrieval harness.
Full 345-sample ClickHouse Loom static results with pinned saved rankings
and checksums will be added to [Community Results](../community_results.md)
after completing the full run against a live Loom deployment, followed by the
indexed-interactive comparison in PR 2.
