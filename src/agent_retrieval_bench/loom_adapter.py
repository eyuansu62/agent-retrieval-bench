"""Static retrieval adapter for ClickHouse Loom.

Connects Agent Retrieval Bench (ARB) to a self-hosted ClickHouse Loom server
via POST /v1/code.search, following docs/adapters/reporting_contract.md:

- Materializes released-corpus snapshots (kind=file rows only, no git
  history and no resolving commit) for indexing into per-snapshot Loom
  namespaces.
- Sends only query_text_for_eval(sample) and snapshot identity to Loom,
  excluding gold, gold_blocks, gold_spans, hard_negative_files, audit,
  and metadata.
- Paginates via next_cursor to preserve full ranking depth for MRR,
  deduplicates file paths at first occurrence, filters to the released
  all_files candidate set before cutoffs, and records dropped paths and
  query truncations.
- Keeps failures in the primary denominator and rescores saved rankings
  offline with ARB's own baseline and bcy_curve evaluators.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .baseline import (
    iter_samples,
    query_text_for_eval,
    recall_at,
    reciprocal_rank,
    target_gold_files,
)
from .bcy_curve import (
    CorpusFileCache,
    DEFAULT_BUDGETS,
    dedupe_paths,
    evaluate_sample as evaluate_bcy_sample,
    load_corpus_manifest,
    load_file_texts,
    mean,
    summarize_rows,
)
from .io import ensure_parent, read_jsonl, write_json, write_jsonl
from .model_report import task_sort_key

LOOM_QUERY_MAX_CHARS = 20_000
LOOM_MAX_TOP_K = 25
DEFAULT_MAX_PAGES = 4
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_NAMESPACE_PREFIX = "arb"

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def snapshot_namespace(
    repo: str,
    base_commit: str,
    prefix: str = DEFAULT_NAMESPACE_PREFIX,
) -> str:
    """Return a deterministic, URL-safe Loom namespace for a (repo, base_commit) snapshot."""
    slug = _NON_ALNUM_RE.sub("-", repo.lower()).strip("-")
    if len(slug) > 40:
        slug = slug[:40].rstrip("-")
    commit_short = re.sub(r"[^a-z0-9]", "", base_commit.lower())[:12]
    digest = hashlib.sha256(f"{repo}@{base_commit}".encode("utf-8")).hexdigest()[:8]
    clean_prefix = _NON_ALNUM_RE.sub("-", prefix.lower()).strip("-") or "arb"
    return f"{clean_prefix}-{slug}-{commit_short}-{digest}"


def sample_split(sample_id: str) -> str:
    """Match the community-results dev/heldout split hash (first byte even -> dev)."""
    first_byte = hashlib.sha256(sample_id.encode("utf-8")).digest()[0]
    return "dev" if first_byte % 2 == 0 else "heldout"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clip_loom_query(query_text: str, max_chars: int = LOOM_QUERY_MAX_CHARS) -> tuple[str, bool]:
    """Clip query text to Loom's CodeSearchInput.query wire limit."""
    if len(query_text) <= max_chars:
        return query_text, False
    return query_text[:max_chars], True


def _safe_relative_path(raw_path: str) -> Path:
    rel = Path(raw_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Refusing unsafe relative path in released corpus: {raw_path!r}")
    return rel


def materialize_snapshot_workspace(
    chunks_path: Path,
    workspace_dir: Path,
) -> dict[str, Any]:
    """Write released kind=file rows from chunks_path into workspace_dir.

    No git metadata or resolving commit history is written, matching the
    reporting contract's released-corpus source-access condition.
    """
    file_texts = load_file_texts(chunks_path)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    total_bytes = 0
    for rel_str, text in sorted(file_texts.items()):
        rel = _safe_relative_path(rel_str)
        target = workspace_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = text.encode("utf-8")
        target.write_bytes(encoded)
        written += 1
        total_bytes += len(encoded)
    return {
        "workspace_dir": str(workspace_dir),
        "chunks_path": str(chunks_path),
        "files_written": written,
        "total_bytes": total_bytes,
    }


def materialize_corpus_snapshots(
    corpus_manifest_path: Path,
    out_dir: Path,
    namespace_prefix: str = DEFAULT_NAMESPACE_PREFIX,
    sample_paths: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Materialize released-corpus workspaces and write namespace_map.json."""
    manifest = load_corpus_manifest(corpus_manifest_path)
    needed_snapshots: set[tuple[str, str]] | None = None
    if sample_paths:
        needed_snapshots = {
            (str(s.get("repo") or ""), str(s.get("base_commit") or ""))
            for s in iter_samples(sample_paths)
            if s.get("repo") and s.get("base_commit")
        }

    entries: list[dict[str, Any]] = []
    namespace_map: dict[str, str] = {}
    for (repo, base_commit), chunks_path in sorted(manifest.items()):
        if needed_snapshots is not None and (repo, base_commit) not in needed_snapshots:
            continue
        resolved_chunks = chunks_path
        if not resolved_chunks.is_absolute() and not resolved_chunks.exists():
            candidate = corpus_manifest_path.parent / chunks_path
            if candidate.exists():
                resolved_chunks = candidate
        ns = snapshot_namespace(repo, base_commit, prefix=namespace_prefix)
        workspace_dir = out_dir / "snapshots" / ns
        stats = materialize_snapshot_workspace(resolved_chunks, workspace_dir)
        key = f"{repo}@{base_commit}"
        namespace_map[key] = ns
        entries.append(
            {
                "repo": repo,
                "base_commit": base_commit,
                "namespace": ns,
                **stats,
            }
        )

    summary = {
        "corpus_manifest_path": str(corpus_manifest_path),
        "namespace_prefix": namespace_prefix,
        "snapshots": len(entries),
        "namespace_map": namespace_map,
        "entries": entries,
    }
    write_json(out_dir / "namespace_map.json", summary)
    return summary


@dataclass(frozen=True)
class LoomSearchConfig:
    base_url: str
    token: str = ""
    top_k: int = LOOM_MAX_TOP_K
    max_pages: int = DEFAULT_MAX_PAGES
    bodies: str = "none"
    fresh: bool = True
    legs: str | None = None
    rerank: str = ""
    llm_legs: str | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    namespace_prefix: str = DEFAULT_NAMESPACE_PREFIX

    def __post_init__(self) -> None:
        if not 1 <= self.top_k <= LOOM_MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {LOOM_MAX_TOP_K}, got {self.top_k}")
        if self.max_pages < 1:
            raise ValueError(f"max_pages must be >= 1, got {self.max_pages}")
        if self.bodies not in ("none", "auto"):
            raise ValueError(f"bodies must be 'none' or 'auto', got {self.bodies!r}")
        if self.legs is not None and self.legs not in ("hybrid", "lexical", "vector"):
            raise ValueError(f"legs must be None, 'hybrid', 'lexical', or 'vector', got {self.legs!r}")
        if self.llm_legs is not None and self.llm_legs not in ("auto", "none"):
            raise ValueError(f"llm_legs must be None, 'auto', or 'none', got {self.llm_legs!r}")


class LoomCodeSearchClient:
    """Minimal stdlib HTTP client for ClickHouse Loom's POST /v1/code.search."""

    def __init__(self, config: LoomSearchConfig) -> None:
        self.config = config
        self._endpoint = f"{config.base_url.rstrip('/')}/v1/code.search"

    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.config.token:
            headers["Authorization"] = f"Bearer {self.config.token}"
        request = urllib.request.Request(
            self._endpoint,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Loom HTTP {exc.code} on /v1/code.search: {detail[:300]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Loom connection error on /v1/code.search: {exc.reason}") from exc

        data = json.loads(raw)
        if not isinstance(data, dict):
            raise RuntimeError("Loom /v1/code.search returned a non-object JSON payload")
        return data

    def search_files(
        self,
        namespace: str,
        query_text: str,
    ) -> dict[str, Any]:
        """Run code.search with cursor pagination and return ranked distinct file paths."""
        clipped_query, query_truncated = clip_loom_query(query_text)
        base_payload: dict[str, Any] = {
            "namespace": namespace,
            "query": clipped_query,
            "top_k": self.config.top_k,
            "bodies": self.config.bodies,
            "fresh": self.config.fresh,
        }
        if self.config.legs is not None:
            base_payload["legs"] = self.config.legs
        if self.config.rerank:
            base_payload["rerank"] = self.config.rerank
        if self.config.llm_legs is not None:
            base_payload["llm_legs"] = self.config.llm_legs

        ranked_paths: list[str] = []
        seen_paths: set[str] = set()
        cursor = ""
        tool_calls = 0
        route = ""
        abstain = False
        abstain_code = ""
        retrieval_confidence = 0.0
        partial = False

        t0 = time.perf_counter()
        for page_index in range(self.config.max_pages):
            payload = dict(base_payload)
            if cursor:
                payload["cursor"] = cursor
                payload["bodies"] = "none"
            data = self._post_json(payload)
            tool_calls += 1

            if page_index == 0:
                route = str(data.get("route") or "")
                abstain = bool(data.get("abstain"))
                abstain_code = str(data.get("abstain_code") or "")
                retrieval_confidence = float(data.get("retrieval_confidence") or 0.0)
            partial = partial or bool(data.get("partial"))

            for unit in data.get("results") or []:
                if not isinstance(unit, dict):
                    continue
                path = str(unit.get("path") or "").strip()
                if path and path not in seen_paths:
                    seen_paths.add(path)
                    ranked_paths.append(path)

            next_cursor = str(data.get("next_cursor") or "")
            if not next_cursor:
                break
            cursor = next_cursor

        elapsed = time.perf_counter() - t0
        return {
            "ranked_files": ranked_paths,
            "retrieval_seconds": elapsed,
            "tool_calls": tool_calls,
            "query_truncated": query_truncated,
            "route": route,
            "abstain": abstain,
            "abstain_code": abstain_code,
            "retrieval_confidence": retrieval_confidence,
            "partial": partial,
        }


def _resolve_manifest_paths(corpus_manifest_path: Path) -> dict[tuple[str, str], Path]:
    raw_manifest = load_corpus_manifest(corpus_manifest_path)
    resolved: dict[tuple[str, str], Path] = {}
    for key, chunks_path in raw_manifest.items():
        if not chunks_path.is_absolute() and not chunks_path.exists():
            candidate = corpus_manifest_path.parent / chunks_path
            if candidate.exists():
                resolved[key] = candidate
                continue
        resolved[key] = chunks_path
    return resolved


def run_static_retrieval(
    sample_paths: Sequence[Path],
    corpus_manifest_path: Path,
    client: LoomCodeSearchClient,
    predictions_out_path: Path,
    namespace_map: dict[str, str] | None = None,
    limit_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Query ClickHouse Loom for each sample and save normalized rankings for rescoring."""
    manifest = _resolve_manifest_paths(corpus_manifest_path)
    candidate_cache: dict[tuple[str, str], set[str]] = {}
    predictions: list[dict[str, Any]] = []

    for index, sample in enumerate(iter_samples(sample_paths)):
        if limit_samples is not None and index >= limit_samples:
            break
        sample_id = str(sample.get("sample_id") or "")
        task_type = str(sample.get("task_type") or "unknown")
        repo = str(sample.get("repo") or "")
        base_commit = str(sample.get("base_commit") or "")
        snapshot_key = f"{repo}@{base_commit}"

        if namespace_map is not None:
            namespace = namespace_map.get(snapshot_key, "")
        else:
            namespace = snapshot_namespace(
                repo,
                base_commit,
                prefix=client.config.namespace_prefix,
            )

        if not namespace:
            predictions.append(
                {
                    "sample_id": sample_id,
                    "task_type": task_type,
                    "repo": repo,
                    "base_commit": base_commit,
                    "namespace": "",
                    "status": "error",
                    "error": f"No Loom namespace mapped for snapshot {snapshot_key}",
                    "ranked_files": [],
                    "retrieval_seconds": 0.0,
                    "tool_calls": 0,
                    "query_truncated": False,
                    "dropped_paths_count": 0,
                }
            )
            continue

        # Only sample['query'] and snapshot identity reach the retriever.
        query_text = query_text_for_eval({"query": sample.get("query") or {}})
        try:
            search_result = client.search_files(namespace=namespace, query_text=query_text)
            raw_ranked = dedupe_paths(search_result["ranked_files"])
            snap = (repo, base_commit)
            if snap not in candidate_cache:
                chunks_path = manifest.get(snap)
                candidate_cache[snap] = (
                    set(load_file_texts(chunks_path).keys()) if chunks_path is not None else set()
                )
            allowed_files = candidate_cache[snap]
            if allowed_files:
                filtered_ranked = [p for p in raw_ranked if p in allowed_files]
                dropped_count = len(raw_ranked) - len(filtered_ranked)
            else:
                filtered_ranked = raw_ranked
                dropped_count = 0

            predictions.append(
                {
                    "sample_id": sample_id,
                    "task_type": task_type,
                    "repo": repo,
                    "base_commit": base_commit,
                    "namespace": namespace,
                    "status": "ok",
                    "ranked_files": filtered_ranked,
                    "retrieval_seconds": round(float(search_result["retrieval_seconds"]), 6),
                    "tool_calls": int(search_result["tool_calls"]),
                    "query_truncated": bool(search_result["query_truncated"]),
                    "dropped_paths_count": dropped_count,
                    "route": search_result["route"],
                    "abstain": search_result["abstain"],
                    "abstain_code": search_result["abstain_code"],
                    "retrieval_confidence": search_result["retrieval_confidence"],
                    "partial": search_result["partial"],
                }
            )
        except Exception as exc:
            predictions.append(
                {
                    "sample_id": sample_id,
                    "task_type": task_type,
                    "repo": repo,
                    "base_commit": base_commit,
                    "namespace": namespace,
                    "status": "error",
                    "error": str(exc),
                    "ranked_files": [],
                    "retrieval_seconds": 0.0,
                    "tool_calls": 0,
                    "query_truncated": len(query_text) > LOOM_QUERY_MAX_CHARS,
                    "dropped_paths_count": 0,
                }
            )

    ensure_parent(predictions_out_path)
    if predictions_out_path.suffix == ".json":
        write_json(predictions_out_path, predictions)
    else:
        write_jsonl(predictions_out_path, predictions)
    return predictions


def load_predictions(path: Path) -> list[dict[str, Any]]:
    """Load saved rankings from either a JSON array or a JSONL file."""
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON array in {path}")
        return payload
    return list(read_jsonl(path))


def _summarize_metric_rows(
    rows: list[dict[str, Any]],
    budgets: tuple[int, ...],
) -> dict[str, Any]:
    if not rows:
        return {
            "samples": 0,
            "Recall@5": 0.0,
            "Recall@10": 0.0,
            "Recall@20": 0.0,
            "MRR": 0.0,
            **{f"BCY@{budget}": 0.0 for budget in budgets},
        }
    bcy_summary = summarize_rows([row["bcy_row"] for row in rows], budgets)
    summary: dict[str, Any] = {
        "samples": len(rows),
        "Recall@5": mean(float(r["Recall@5"]) for r in rows),
        "Recall@10": mean(float(r["Recall@10"]) for r in rows),
        "Recall@20": mean(float(r["Recall@20"]) for r in rows),
        "MRR": mean(float(r["MRR"]) for r in rows),
    }
    for budget in budgets:
        summary[f"BCY@{budget}"] = float(bcy_summary[f"BCY@{budget}"])
    return summary


def evaluate_saved_rankings(
    sample_paths: Sequence[Path],
    corpus_manifest_path: Path,
    predictions_path: Path,
    out_path: Path | None = None,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
) -> dict[str, Any]:
    """Offline rescoring of saved rankings using ARB's baseline and bcy_curve evaluators."""
    budget_tuple = tuple(sorted({int(b) for b in budgets if int(b) > 0}))
    manifest = _resolve_manifest_paths(corpus_manifest_path)
    corpus_cache = CorpusFileCache(manifest)
    predictions_by_id = {
        str(row.get("sample_id") or ""): row
        for row in load_predictions(predictions_path)
        if row.get("sample_id")
    }

    scored_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    failed_sample_ids: list[str] = []
    truncated_queries = 0
    total_dropped_paths = 0
    total_retrieval_seconds = 0.0
    total_tool_calls = 0

    for sample in iter_samples(sample_paths):
        gold_files = target_gold_files(sample)
        if not gold_files:
            continue
        sample_id = str(sample.get("sample_id") or "")
        task_type = str(sample.get("task_type") or "unknown")
        repo = str(sample.get("repo") or "")
        base_commit = str(sample.get("base_commit") or "")
        split = sample_split(sample_id)

        pred = predictions_by_id.get(sample_id)
        is_valid = pred is not None and pred.get("status", "ok") == "ok"

        if is_valid:
            raw_ranked = dedupe_paths(str(p) for p in (pred.get("ranked_files") or []))
            unknown_paths = [
                p for p in raw_ranked if corpus_cache.file_text(repo, base_commit, p) is None
            ]
            if unknown_paths:
                is_valid = False
                ranked_files: list[str] = []
            else:
                ranked_files = raw_ranked
        else:
            ranked_files = []

        if pred is not None:
            if pred.get("query_truncated"):
                truncated_queries += 1
            total_dropped_paths += int(pred.get("dropped_paths_count") or 0)
            total_retrieval_seconds += float(pred.get("retrieval_seconds") or 0.0)
            total_tool_calls += int(pred.get("tool_calls") or 0)

        gold_set = set(gold_files)
        detail = {
            "sample_id": sample_id,
            "task_type": task_type,
            "repo": repo,
            "base_commit": base_commit,
            "top_files": ranked_files[:20],
        }
        bcy_row = evaluate_bcy_sample(detail, gold_files, corpus_cache, budget_tuple)
        row = {
            "sample_id": sample_id,
            "task_type": task_type,
            "split": split,
            "valid": is_valid,
            "Recall@5": recall_at(gold_set, ranked_files, 5) if is_valid else 0.0,
            "Recall@10": recall_at(gold_set, ranked_files, 10) if is_valid else 0.0,
            "Recall@20": recall_at(gold_set, ranked_files, 20) if is_valid else 0.0,
            "MRR": reciprocal_rank(gold_set, ranked_files) if is_valid else 0.0,
            "bcy_row": bcy_row,
        }
        scored_rows.append(row)
        if is_valid:
            valid_rows.append(row)
        else:
            failed_sample_ids.append(sample_id)

    by_task: dict[str, list[dict[str, Any]]] = {}
    by_split: dict[str, list[dict[str, Any]]] = {}
    for row in scored_rows:
        by_task.setdefault(row["task_type"], []).append(row)
        by_split.setdefault(row["split"], []).append(row)

    report = {
        "source_access": "released_corpus",
        "candidate_filter": "all_files",
        "predictions_path": str(predictions_path),
        "predictions_sha256": sha256_file(predictions_path),
        "sample_checksums": {str(p): sha256_file(p) for p in sample_paths},
        "total_samples": len(scored_rows),
        "valid_samples": len(valid_rows),
        "failed_samples": len(failed_sample_ids),
        "failed_sample_ids": failed_sample_ids,
        "truncated_queries": truncated_queries,
        "total_dropped_paths": total_dropped_paths,
        "mean_retrieval_seconds": (
            total_retrieval_seconds / len(scored_rows) if scored_rows else 0.0
        ),
        "mean_tool_calls": total_tool_calls / len(scored_rows) if scored_rows else 0.0,
        "overall": _summarize_metric_rows(scored_rows, budget_tuple),
        "valid_only": _summarize_metric_rows(valid_rows, budget_tuple),
        "by_task": {
            task: _summarize_metric_rows(rows, budget_tuple)
            for task, rows in sorted(by_task.items(), key=lambda item: task_sort_key(item[0]))
        },
        "by_split": {
            split: _summarize_metric_rows(rows, budget_tuple)
            for split, rows in sorted(by_split.items())
        },
    }
    if out_path is not None:
        write_json(out_path, report)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agent_retrieval_bench.loom_adapter",
        description="Static retrieval adapter for ClickHouse Loom on Agent Retrieval Bench.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_mat = sub.add_parser(
        "materialize",
        help="Materialize released-corpus workspaces and namespace_map.json for Loom indexing.",
    )
    p_mat.add_argument("--corpus-manifest", type=Path, required=True)
    p_mat.add_argument("--out-dir", type=Path, required=True)
    p_mat.add_argument("--samples", type=Path, nargs="*", default=None)
    p_mat.add_argument("--namespace-prefix", default=DEFAULT_NAMESPACE_PREFIX)

    p_run = sub.add_parser(
        "run",
        help="Query a running ClickHouse Loom server (/v1/code.search) and save rankings.",
    )
    p_run.add_argument("--samples", type=Path, nargs="+", required=True)
    p_run.add_argument("--corpus-manifest", type=Path, required=True)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--base-url", default=os.environ.get("LOOM_BASE_URL", "http://127.0.0.1:7971"))
    p_run.add_argument("--token", default=os.environ.get("LOOM_TOKEN", ""))
    p_run.add_argument("--namespace-map", type=Path, default=None)
    p_run.add_argument("--namespace-prefix", default=DEFAULT_NAMESPACE_PREFIX)
    p_run.add_argument("--top-k", type=int, default=LOOM_MAX_TOP_K)
    p_run.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES)
    p_run.add_argument("--legs", choices=["hybrid", "lexical", "vector"], default=None)
    p_run.add_argument("--rerank", default="")
    p_run.add_argument("--llm-legs", choices=["auto", "none"], default=None)
    p_run.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    p_run.add_argument("--limit-samples", type=int, default=None)

    p_eval = sub.add_parser(
        "evaluate",
        help="Rescore saved rankings offline with ARB's baseline and bcy_curve evaluators.",
    )
    p_eval.add_argument("--samples", type=Path, nargs="+", required=True)
    p_eval.add_argument("--corpus-manifest", type=Path, required=True)
    p_eval.add_argument("--predictions", type=Path, required=True)
    p_eval.add_argument("--out", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "materialize":
        summary = materialize_corpus_snapshots(
            corpus_manifest_path=args.corpus_manifest,
            out_dir=args.out_dir,
            namespace_prefix=args.namespace_prefix,
            sample_paths=args.samples,
        )
        print(json.dumps({"snapshots": summary["snapshots"], "out_dir": str(args.out_dir)}))
        return 0

    if args.command == "run":
        ns_map: dict[str, str] | None = None
        if args.namespace_map is not None:
            raw = json.loads(args.namespace_map.read_text(encoding="utf-8"))
            ns_map = raw.get("namespace_map", raw)
        client = LoomCodeSearchClient(
            LoomSearchConfig(
                base_url=args.base_url,
                token=args.token,
                top_k=args.top_k,
                max_pages=args.max_pages,
                legs=args.legs,
                rerank=args.rerank,
                llm_legs=args.llm_legs,
                timeout_seconds=args.timeout,
                namespace_prefix=args.namespace_prefix,
            )
        )
        preds = run_static_retrieval(
            sample_paths=args.samples,
            corpus_manifest_path=args.corpus_manifest,
            client=client,
            predictions_out_path=args.out,
            namespace_map=ns_map,
            limit_samples=args.limit_samples,
        )
        ok_count = sum(1 for p in preds if p.get("status") == "ok")
        print(json.dumps({"samples": len(preds), "ok": ok_count, "out": str(args.out)}))
        return 0 if ok_count == len(preds) else 1

    if args.command == "evaluate":
        report = evaluate_saved_rankings(
            sample_paths=args.samples,
            corpus_manifest_path=args.corpus_manifest,
            predictions_path=args.predictions,
            out_path=args.out,
        )
        print(json.dumps(report["overall"], indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
