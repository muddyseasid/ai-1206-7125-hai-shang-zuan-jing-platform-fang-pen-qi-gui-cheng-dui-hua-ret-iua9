"""End-to-end integration tests for CLI, HTTP API, dirty samples, and cache invalidation."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from offshore_bop_rag.bop_coordinator import OffshoreBopCoordinator
from offshore_bop_rag.server import create_server


ROOT = Path(__file__).resolve().parents[1]


class TestEndToEndOffshoreBopRag(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "e2e.sqlite"
        self.export_path = Path(self.tmp.name) / "ledger_export.json"
        self.coord = OffshoreBopCoordinator(
            db_path=self.db_path,
            policy_path=ROOT / "configs" / "offshore_rag_policy.json",
            seed_path=ROOT / "configs" / "bop_sop_seed.json",
            ledger_export_path=self.export_path,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_demo_and_degraded_pipelines(self) -> None:
        demo = self.coord.run_demo()
        self.assertEqual(demo["mode"], "demo")
        self.assertFalse(demo["primary_dialog"]["grounding"]["refused"])
        self.assertIn("SOP-ANN-01-R2", demo["primary_dialog"]["grounding"]["cited_clause_ids"])
        self.assertTrue(demo["ledger_summary"]["valid"])
        self.assertTrue(Path(demo["ledger_export_path"]).is_file())

        degraded = self.coord.run_degraded()
        self.assertTrue(degraded["acl_restricted_refusal"]["refused"])
        self.assertEqual(degraded["acl_restricted_refusal"]["reason"], "ACL_SHEAR_RAM_RESTRICTED")
        self.assertTrue(degraded["ood_refusal"]["refused"])
        self.assertEqual(degraded["ood_refusal"]["reason"], "LOW_EVIDENCE_OOD")
        self.assertIn("REVISION_GRAPH_CYCLE", degraded["revision_cycle_caught"])
        self.assertIn("STALE_VERSION_CONFLICT", degraded["stale_edition_rejected"])

    def test_edition_publish_broadcasts_invalidation_to_all_three_caches(self) -> None:
        # Warm up caches
        self.coord.ask_dialog("IWCF一级监督", ["环形防喷器 5000psi 低压试压"])
        self.coord.ledger.verify_chain()
        self.assertEqual(self.coord.acl_pruner.cache_size, 1)
        self.assertEqual(self.coord.rev_resolver.cache_size, 1)

        state1 = self.coord.vault.get_state()
        new_clause = dict(self.coord.seed_bundle["clauses"][1])
        new_clause["clause_id"] = "SOP-ANN-01-R3"
        new_clause["revision"] = 3
        new_clause["text"] = "环形防喷器新版低压300psi稳压5分钟。"

        state2 = self.coord.vault.publish_edition(
            edition_id="BOP-SOP-2026-R4",
            clauses=[new_clause],
            expected_version=state1.current_version,
        )
        self.assertEqual(self.coord.acl_pruner.cache_size, 0)
        self.assertEqual(self.coord.rev_resolver.cache_size, 0)
        self.assertEqual(self.coord.acl_pruner.config_hash, state2.config_hash)
        self.assertEqual(self.coord.rev_resolver.config_hash, state2.config_hash)
        self.assertEqual(self.coord.ledger.config_hash, state2.config_hash)

    def test_offline_eval_suite_from_sample_data(self) -> None:
        rep = self.coord.evaluate_suite()
        self.assertEqual(rep["status"], "OK")
        self.assertEqual(rep["normal_evaluated_count"], 3)
        self.assertEqual(rep["acl_empty_pool_count"], 1)
        self.assertEqual(rep["empty_relevant_count"], 1)
        self.assertAlmostEqual(rep["mean_recall_at_k"], 1.0, places=6)
        self.assertAlmostEqual(rep["refusal_accuracy"], 1.0, places=6)

    def test_http_server_routes_happy_and_error_paths(self) -> None:
        server = create_server(host="127.0.0.1", port=0, coordinator=self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def _req(method: str, path: str, body: bytes | None = None) -> tuple[int, dict]:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=body,
                    method=method,
                    headers={"Content-Type": "application/json"} if body is not None else {},
                )
                try:
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as err:
                    return err.code, json.loads(err.read().decode("utf-8"))

            st, health = _req("GET", "/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(health["status"], "ok")

            st, routes = _req("GET", "/routes")
            self.assertEqual(st, 200)
            route_paths = {(r["method"], r["path"]) for r in routes["routes"]}
            self.assertIn(("POST", "/api/rag/ask"), route_paths)
            self.assertIn(("GET", "/api/ledger/chain"), route_paths)

            st, ask_res = _req(
                "POST",
                "/api/rag/ask",
                json.dumps({"role": "IWCF一级监督", "turns": ["环形防喷器 5000psi 低压试压"]}).encode("utf-8"),
            )
            self.assertEqual(st, 200)
            self.assertFalse(ask_res["grounding"]["refused"])

            st, acl_res = _req(
                "POST",
                "/api/rag/acl-prune",
                json.dumps({"role": "甲板见习", "cert_valid": True}).encode("utf-8"),
            )
            self.assertEqual(st, 200)
            self.assertEqual(acl_res["permitted_clause_ids"], ["SOP-GEN-01-R1"])

            st, ground_res = _req(
                "POST",
                "/api/rag/ground",
                json.dumps({"cited_clauses": [], "logits": [], "acl_denied": True}).encode("utf-8"),
            )
            self.assertEqual(st, 200)
            self.assertTrue(ground_res["refused"])

            st, state_res = _req("GET", "/api/editions/state")
            self.assertEqual(st, 200)
            ver = state_res["current_version"]

            st, pub_res = _req(
                "POST",
                "/api/editions/publish",
                json.dumps(
                    {
                        "edition_id": "BOP-API-R9",
                        "expected_version": ver,
                        "clauses": [self.coord.seed_bundle["clauses"][1]],
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(st, 200)
            self.assertEqual(pub_res["current_version"], ver + 1)

            st, stale_res = _req(
                "POST",
                "/api/editions/revoke",
                json.dumps({"edition_id": "BOP-API-R9", "expected_version": ver}).encode("utf-8"),
            )
            self.assertEqual(st, 409)
            self.assertEqual(stale_res["code"], "STALE_VERSION_CONFLICT")

            st, rev_res = _req(
                "POST",
                "/api/editions/revoke",
                json.dumps({"edition_id": "BOP-API-R9", "expected_version": ver + 1}).encode("utf-8"),
            )
            self.assertEqual(st, 200)

            st, eval_res = _req("POST", "/api/eval/rag", json.dumps({"k": 3}).encode("utf-8"))
            self.assertEqual(st, 200)
            self.assertEqual(eval_res["status"], "OK")

            st, chain_res = _req("GET", "/api/ledger/chain")
            self.assertEqual(st, 200)
            self.assertTrue(chain_res["valid"])

            # Invalid requests must return HTTP 400 JSON
            st_bad, bad_json = _req("POST", "/api/rag/ask", b"{not-json")
            self.assertEqual(st_bad, 400)
            self.assertEqual(bad_json["code"], "MALFORMED_JSON")

            st_unk, unk_res = _req("GET", "/api/nonexistent")
            self.assertEqual(st_unk, 400)
            self.assertEqual(unk_res["code"], "UNKNOWN_ROUTE")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_subcommands_execute_cleanly(self) -> None:
        env = {"PYTHONPATH": str(ROOT / "src")}
        for args in (
            ["--db-path", str(self.db_path), "demo"],
            ["--db-path", str(self.db_path), "degraded"],
            ["--db-path", str(self.db_path), "ask", "--role", "IWCF一级监督", "--turn", "半封闸板10000psi试压"],
            ["--db-path", str(self.db_path), "edition", "state"],
            ["--db-path", str(self.db_path), "eval"],
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "offshore_bop_rag.cli", *args],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            parsed = json.loads(proc.stdout)
            self.assertIsInstance(parsed, dict)

    def test_expired_cert_in_e2e_never_exposes_clauses(self) -> None:
        res = self.coord.ask_dialog(
            role="IWCF一级监督",
            turns=["全封剪切闸板15000psi试压"],
            cert_valid=False,
        )
        self.assertTrue(res["grounding"]["refused"])
        self.assertEqual(res["grounding"]["refusal_reason"], "ACL_CERT_EXPIRED")
        self.assertEqual(res["retrieval"]["hits"], [])


if __name__ == "__main__":
    unittest.main()
