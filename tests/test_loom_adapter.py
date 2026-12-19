from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from agent_retrieval_bench.loom_adapter import (
    LOOM_QUERY_MAX_CHARS,
    LoomCodeSearchClient,
    LoomSearchConfig,
    clip_loom_query,
    evaluate_saved_rankings,
    materialize_corpus_snapshots,
    run_static_retrieval,
    snapshot_namespace,
)


class _MockLoomState:
    def __init__(self) -> None:
        self.requests: list[tuple[dict[str, str], dict[str, Any]]] = []
        self.responses_by_key: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}


def _start_mock_loom_server(state: _MockLoomState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/v1/code.search":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw)
            headers = {k.lower(): v for k, v in self.headers.items()}
            state.requests.append((headers, payload))

            ns = str(payload.get("namespace") or "")
            cursor = str(payload.get("cursor") or "")
            status, body = state.responses_by_key.get(
                (ns, cursor),
                (200, {"results": [], "route": "hybrid", "next_cursor": "", "has_more": False}),
            )
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


class LoomAdapterTest(unittest.TestCase):
    def _write_fixture_corpus(self, root: Path) -> tuple[Path, Path, str, str]:
        repo = "acme/widget"
        commit = "1234567890abcdef1234567890abcdef12345678"
        chunks_path = root / "corpus" / "acme_widget.jsonl"
        chunks_path.parent.mkdir(parents=True, exist_ok=True)
        chunks = [
            {"kind": "file", "path": "src/core.py", "text": "def compute(x):\n    return x + 1\n"},
            {"kind": "symbol", "path": "src/core.py", "text": "def compute(x): return x + 1"},
            {"kind": "file", "path": "src/helper.py", "text": "def helper():\n    return 42\n"},
            {"kind": "file", "path": "tests/test_core.py", "text": "def test_compute():\n    assert True\n"},
        ]
        chunks_path.write_text("\n".join(json.dumps(r) for r in chunks) + "\n", encoding="utf-8")

        manifest_path = root / "corpus" / "corpus_manifest.jsonl"
        manifest_path.write_text(
            json.dumps(
                {
                    "repo": repo,
                    "base_commit": commit,
                    "chunks_path": str(chunks_path),
                    "status": "ok",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        samples_path = root / "samples.jsonl"
        samples = [
            {
                "sample_id": "trace2code::acme::1",
                "task_type": "trace2code",
                "repo": repo,
                "base_commit": commit,
                "query": {"error": "ValueError in compute", "frame": "tests/test_core.py"},
                "gold": {"root_cause_files": ["src/core.py"]},
                "metadata": {"fix_commit": "deadbeef", "secret_leak": "must_not_be_sent"},
            },
            {
                "sample_id": "code2test::acme::2",
                "task_type": "code2test",
                "repo": repo,
                "base_commit": commit,
                "query": {"intent": "Add tests for compute"},
                "gold": {"related_tests": ["tests/test_core.py"]},
            },
        ]
        samples_path.write_text("\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8")
        return samples_path, manifest_path, repo, commit

    def test_snapshot_namespace_and_clip_query(self) -> None:
        ns1 = snapshot_namespace("ClickHouse/ClickHouse", "abcdef0123456789abcdef0123456789abcdef01")
        ns2 = snapshot_namespace("ClickHouse/ClickHouse", "abcdef0123456789abcdef0123456789abcdef01")
        self.assertEqual(ns1, ns2)
        self.assertTrue(ns1.startswith("arb-clickhouse-clickhouse-abcdef012345-"))

        short, truncated = clip_loom_query("hello")
        self.assertEqual(short, "hello")
        self.assertFalse(truncated)

        long_text = "x" * (LOOM_QUERY_MAX_CHARS + 50)
        clipped, truncated = clip_loom_query(long_text)
        self.assertEqual(len(clipped), LOOM_QUERY_MAX_CHARS)
        self.assertTrue(truncated)

    def test_materialize_released_corpus_only_writes_file_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples_path, manifest_path, repo, commit = self._write_fixture_corpus(root)
            out_dir = root / "materialized"
            summary = materialize_corpus_snapshots(
                corpus_manifest_path=manifest_path,
                out_dir=out_dir,
                sample_paths=[samples_path],
            )
            self.assertEqual(summary["snapshots"], 1)
            ns = summary["namespace_map"][f"{repo}@{commit}"]
            ws = out_dir / "snapshots" / ns
            self.assertTrue((ws / "src/core.py").exists())
            self.assertTrue((ws / "src/helper.py").exists())
            self.assertTrue((ws / "tests/test_core.py").exists())
            self.assertFalse((ws / ".git").exists())

    def test_run_and_evaluate_with_pagination_filtering_and_error_denominator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples_path, manifest_path, repo, commit = self._write_fixture_corpus(root)
            ns = snapshot_namespace(repo, commit)

            state = _MockLoomState()
            state.responses_by_key[(ns, "")] = (
                200,
                {
                    "results": [
                        {"path": "outside/unreleased.py", "unit_id": "u0"},
                        {"path": "src/helper.py", "unit_id": "u1"},
                        {"path": "src/helper.py", "unit_id": "u2"},
                    ],
                    "route": "hybrid",
                    "next_cursor": "page2",
                    "has_more": True,
                    "abstain": False,
                    "retrieval_confidence": 0.87,
                },
            )
            state.responses_by_key[(ns, "page2")] = (
                200,
                {
                    "results": [
                        {"path": "src/core.py", "unit_id": "u3"},
                        {"path": "tests/test_core.py", "unit_id": "u4"},
                    ],
                    "route": "hybrid",
                    "next_cursor": "",
                    "has_more": False,
                },
            )

            server, base_url = _start_mock_loom_server(state)
            try:
                client = LoomCodeSearchClient(
                    LoomSearchConfig(
                        base_url=base_url,
                        token="test-token-123",
                        top_k=25,
                        max_pages=4,
                        legs="hybrid",
                        llm_legs="none",
                    )
                )
                preds_path = root / "out" / "predictions.jsonl"
                preds = run_static_retrieval(
                    sample_paths=[samples_path],
                    corpus_manifest_path=manifest_path,
                    client=client,
                    predictions_out_path=preds_path,
                )
            finally:
                server.shutdown()
                server.server_close()

            self.assertEqual(len(preds), 2)
            first_headers, first_payload = state.requests[0]
            self.assertEqual(first_headers.get("authorization"), "Bearer test-token-123")
            self.assertEqual(first_payload["bodies"], "none")
            self.assertTrue(first_payload["fresh"])
            self.assertEqual(first_payload["legs"], "hybrid")
            self.assertEqual(first_payload["llm_legs"], "none")
            self.assertNotIn("secret_leak", first_payload["query"])
            self.assertNotIn("deadbeef", first_payload["query"])

            self.assertEqual(preds[0]["status"], "ok")
            self.assertEqual(preds[0]["dropped_paths_count"], 1)
            self.assertEqual(preds[0]["tool_calls"], 2)
            self.assertEqual(
                preds[0]["ranked_files"],
                ["src/helper.py", "src/core.py", "tests/test_core.py"],
            )

            report_path = root / "out" / "results.json"
            report = evaluate_saved_rankings(
                sample_paths=[samples_path],
                corpus_manifest_path=manifest_path,
                predictions_path=preds_path,
                out_path=report_path,
            )
            self.assertTrue(report_path.exists())
            self.assertEqual(report["total_samples"], 2)
            self.assertEqual(report["valid_samples"], 2)
            self.assertEqual(report["failed_samples"], 0)
            self.assertAlmostEqual(report["overall"]["Recall@5"], 1.0)
            self.assertAlmostEqual(report["overall"]["MRR"], (0.5 + 1.0 / 3.0) / 2.0, places=6)
            self.assertAlmostEqual(report["overall"]["BCY@8000"], 1.0)
            self.assertIn("trace2code", report["by_task"])
            self.assertIn("code2test", report["by_task"])

    def test_failed_sample_stays_in_primary_denominator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples_path, manifest_path, repo, commit = self._write_fixture_corpus(root)
            ns = snapshot_namespace(repo, commit)

            state = _MockLoomState()
            state.responses_by_key[(ns, "")] = (500, {"error": "backend unavailable"})

            server, base_url = _start_mock_loom_server(state)
            try:
                client = LoomCodeSearchClient(LoomSearchConfig(base_url=base_url))
                preds_path = root / "predictions.jsonl"
                preds = run_static_retrieval(
                    sample_paths=[samples_path],
                    corpus_manifest_path=manifest_path,
                    client=client,
                    predictions_out_path=preds_path,
                )
            finally:
                server.shutdown()
                server.server_close()

            self.assertTrue(all(p["status"] == "error" for p in preds))
            report = evaluate_saved_rankings(
                sample_paths=[samples_path],
                corpus_manifest_path=manifest_path,
                predictions_path=preds_path,
            )
            self.assertEqual(report["total_samples"], 2)
            self.assertEqual(report["valid_samples"], 0)
            self.assertEqual(report["failed_samples"], 2)
            self.assertEqual(report["overall"]["Recall@5"], 0.0)
            self.assertEqual(report["overall"]["MRR"], 0.0)


    def test_unknown_path_in_saved_rankings_fails_sample_on_rescore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples_path, manifest_path, repo, commit = self._write_fixture_corpus(root)
            preds_path = root / "predictions.json"
            preds_path.write_text(
                json.dumps(
                    [
                        {
                            "sample_id": "trace2code::acme::1",
                            "repo": repo,
                            "base_commit": commit,
                            "status": "ok",
                            "ranked_files": ["src/core.py"],
                        },
                        {
                            "sample_id": "code2test::acme::2",
                            "repo": repo,
                            "base_commit": commit,
                            "status": "ok",
                            "ranked_files": ["does/not/exist.py"],
                        },
                    ]
                ),
                encoding="utf-8",
            )
            report = evaluate_saved_rankings(
                sample_paths=[samples_path],
                corpus_manifest_path=manifest_path,
                predictions_path=preds_path,
            )
            self.assertEqual(report["total_samples"], 2)
            self.assertEqual(report["valid_samples"], 1)
            self.assertEqual(report["failed_samples"], 1)
            self.assertEqual(report["failed_sample_ids"], ["code2test::acme::2"])
            self.assertAlmostEqual(report["overall"]["Recall@5"], 0.5)
            self.assertAlmostEqual(report["valid_only"]["Recall@5"], 1.0)

    def test_cli_materialize_run_evaluate_end_to_end(self) -> None:
        from agent_retrieval_bench.loom_adapter import main as loom_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples_path, manifest_path, repo, commit = self._write_fixture_corpus(root)
            out_dir = root / "loom_work"
            rc_mat = loom_main(
                [
                    "materialize",
                    "--corpus-manifest",
                    str(manifest_path),
                    "--samples",
                    str(samples_path),
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc_mat, 0)
            ns_map_path = out_dir / "namespace_map.json"
            self.assertTrue(ns_map_path.exists())
            ns_data = json.loads(ns_map_path.read_text(encoding="utf-8"))
            ns = ns_data["namespace_map"][f"{repo}@{commit}"]

            state = _MockLoomState()
            state.responses_by_key[(ns, "")] = (
                200,
                {
                    "results": [{"path": "src/core.py"}, {"path": "tests/test_core.py"}],
                    "route": "hybrid",
                    "next_cursor": "",
                },
            )
            server, base_url = _start_mock_loom_server(state)
            try:
                preds_path = out_dir / "predictions.jsonl"
                rc_run = loom_main(
                    [
                        "run",
                        "--base-url",
                        base_url,
                        "--namespace-map",
                        str(ns_map_path),
                        "--corpus-manifest",
                        str(manifest_path),
                        "--samples",
                        str(samples_path),
                        "--out",
                        str(preds_path),
                    ]
                )
                self.assertEqual(rc_run, 0)
            finally:
                server.shutdown()
                server.server_close()

            res_path = out_dir / "results.json"
            rc_eval = loom_main(
                [
                    "evaluate",
                    "--corpus-manifest",
                    str(manifest_path),
                    "--samples",
                    str(samples_path),
                    "--predictions",
                    str(preds_path),
                    "--out",
                    str(res_path),
                ]
            )
            self.assertEqual(rc_eval, 0)
            report = json.loads(res_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(report["overall"]["Recall@5"], 1.0)

if __name__ == "__main__":
    unittest.main()
