"""Command-line interface for offshore BOP SOP conversational RAG and edition vault."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from offshore_bop_rag.bop_coordinator import DomainException, OffshoreBopCoordinator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="offshore-bop-rag",
        description="Offshore drilling platform BOP SOP retrieval, ACL pruning, and ledger CLI",
    )
    parser.add_argument("--db-path", help="SQLite WAL file path")
    parser.add_argument("--policy-path", help="Policy JSON path")
    parser.add_argument("--seed-path", help="Seed SOP JSON path")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run standard offshore BOP dialog retrieval and verification demo")
    sub.add_parser("degraded", help="Run dirty/degraded boundary and refusal demonstrations")

    ask_p = sub.add_parser("ask", help="Run multi-turn BOP SOP retrieval and grounding")
    ask_p.add_argument("--role", required=True, help="Operator role (e.g. IWCF一级监督 / l2_driller)")
    ask_p.add_argument("--turn", action="append", dest="turns", required=True, help="Dialog turn text (repeatable)")
    ask_p.add_argument("--as-of", default="2026-06-15T08:00:00Z", help="UTC timestamp for revision resolution")
    ask_p.add_argument("--expired-cert", action="store_true", help="Simulate expired well-control certificate")
    ask_p.add_argument("--top-k", type=int, default=3, help="Top-k retrieved SOP clauses")
    ask_p.add_argument("--request-id", default=None, help="Idempotency key: retries replay the same verdict")

    ed_p = sub.add_parser("edition", help="Inspect, publish, or revoke SOP editions")
    ed_sub = ed_p.add_subparsers(dest="edition_action", required=True)
    ed_sub.add_parser("state", help="Show current vault version, config_hash, and editions")

    pub_p = ed_sub.add_parser("publish", help="Publish a SOP edition with optimistic version lock")
    pub_p.add_argument("--edition-id", required=True)
    pub_p.add_argument("--expected-version", type=int, required=True)
    pub_p.add_argument("--clauses-file", required=True, help="JSON file containing a clauses list or {clauses: [...]}")
    pub_p.add_argument("--effective-start", default="2026-01-01T00:00:00Z")
    pub_p.add_argument("--effective-end", default=None)

    rev_p = ed_sub.add_parser("revoke", help="Revoke an edition with optimistic version lock")
    rev_p.add_argument("--edition-id", required=True)
    rev_p.add_argument("--expected-version", type=int, required=True)
    rev_p.add_argument("--reason", default="CLI_REVOKED")

    eval_p = sub.add_parser("eval", help="Run offline Recall@k, MRR, and faithfulness evaluation")
    eval_p.add_argument("--cases-file", help="Path to evaluation suite JSON")
    eval_p.add_argument("--k", type=int, default=3)

    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    coord = OffshoreBopCoordinator(
        db_path=args.db_path,
        policy_path=args.policy_path,
        seed_path=args.seed_path,
    )

    try:
        output: dict[str, Any]
        if args.command == "demo":
            output = coord.run_demo()
        elif args.command == "degraded":
            output = coord.run_degraded()
        elif args.command == "ask":
            output = coord.ask_dialog(
                role=args.role,
                turns=args.turns,
                cert_valid=not args.expired_cert,
                as_of_utc=args.as_of,
                top_k=args.top_k,
                request_id=args.request_id,
            )
        elif args.command == "edition":
            if args.edition_action == "state":
                output = coord.vault.get_state().to_dict()
            elif args.edition_action == "publish":
                raw = json.loads(Path(args.clauses_file).read_text(encoding="utf-8"))
                clauses = raw["clauses"] if isinstance(raw, dict) and "clauses" in raw else raw
                state = coord.vault.publish_edition(
                    edition_id=args.edition_id,
                    clauses=clauses,
                    expected_version=args.expected_version,
                    effective_start_utc=args.effective_start,
                    effective_end_utc=args.effective_end,
                )
                output = state.to_dict()
            else:
                state = coord.vault.revoke_edition(
                    edition_id=args.edition_id,
                    expected_version=args.expected_version,
                    reason=args.reason,
                )
                output = state.to_dict()
        elif args.command == "eval":
            cases = None
            suite_id = "OFFSHORE-BOP-EVAL-CLI"
            if args.cases_file:
                raw_suite = json.loads(Path(args.cases_file).read_text(encoding="utf-8"))
                cases = raw_suite["cases"] if isinstance(raw_suite, dict) else raw_suite
                if isinstance(raw_suite, dict) and "eval_suite_id" in raw_suite:
                    suite_id = str(raw_suite["eval_suite_id"])
            output = coord.evaluate_suite(cases=cases, k=args.k, eval_suite_id=suite_id)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2

        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except DomainException as exc:
        err = {"error": str(exc), "code": getattr(exc, "code", "DOMAIN_ERROR")}
        print(json.dumps(err, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(run_cli())
