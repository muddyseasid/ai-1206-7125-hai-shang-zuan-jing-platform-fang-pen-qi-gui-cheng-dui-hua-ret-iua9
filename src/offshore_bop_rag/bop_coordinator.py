"""Top-level coordinator wiring all eight offshore BOP RAG modules and cache invalidation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

from offshore_bop_rag.bop_dialog_lexer import BopDialogLexerService, DialogLexerError
from offshore_bop_rag.choke_clause_fuser import ChokeClauseFuserService, ClauseFuserError
from offshore_bop_rag.offshore_edition_vault import (
    OffshoreEditionVaultService,
    StaleEditionError,
    VaultValidationError,
)
from offshore_bop_rag.offshore_rag_eval import (
    EvalCaseInput,
    OffshoreRagEvalService,
    RagEvalError,
)
from offshore_bop_rag.offshore_wal_db import OffshoreWalDatabase
from offshore_bop_rag.pressure_ground_check import (
    GroundingCheckError,
    PressureGroundCheckService,
)
from offshore_bop_rag.ram_rev_resolver import (
    RamRevResolverService,
    RevisionCycleError,
    RevisionWindowError,
)
from offshore_bop_rag.rig_cite_ledger import LedgerIntegrityError, RigCiteLedgerService
from offshore_bop_rag.wellctrl_acl_pruner import (
    AclValidationError,
    WellCtrlAclPrunerService,
)


EQUIPMENT_TO_SCOPE: dict[str, str] = {
    "annular_bop": "annular_test",
    "pipe_ram": "pipe_ram_test",
    "blind_shear_ram": "blind_shear_ram",
    "choke_manifold": "choke_kill_manifold",
    "rov_panel": "subsea_rov_override",
    "accumulator": "deck_general",
}


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class OffshoreBopCoordinator:
    """Coordinates dialog lexing, ACL pruning, revision DAG filtering, RRF, grounding, and ledger."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        policy_path: Path | str | None = None,
        seed_path: Path | str | None = None,
        ledger_export_path: Path | str | None = None,
    ) -> None:
        root = default_project_root()
        resolved_policy = Path(
            policy_path or os.environ.get("OFFSHORE_BOP_POLICY_PATH") or (root / "configs" / "offshore_rag_policy.json")
        )
        resolved_seed = Path(
            seed_path or os.environ.get("OFFSHORE_BOP_SEED_PATH") or (root / "configs" / "bop_sop_seed.json")
        )
        resolved_db = Path(
            db_path or os.environ.get("OFFSHORE_BOP_DB_PATH") or (root / "data" / "offshore_bop_rag.sqlite")
        )
        default_export = (
            Path(db_path).parent / "rig_cite_ledger.json"
            if db_path is not None
            else (root / "data" / "rig_cite_ledger.json")
        )
        self.ledger_export_path = Path(
            ledger_export_path
            or os.environ.get("OFFSHORE_BOP_LEDGER_EXPORT")
            or default_export
        )

        self.policy: dict[str, Any] = json.loads(resolved_policy.read_text(encoding="utf-8"))
        self.seed_bundle: dict[str, Any] = json.loads(resolved_seed.read_text(encoding="utf-8"))
        self.db = OffshoreWalDatabase(resolved_db)

        self.vault = OffshoreEditionVaultService(self.db, self.policy, self.seed_bundle)
        initial_hash = self.vault.get_state().config_hash

        self.lexer = BopDialogLexerService()
        self.acl_pruner = WellCtrlAclPrunerService(self.policy, config_hash=initial_hash)
        self.rev_resolver = RamRevResolverService(config_hash=initial_hash)
        self.fuser = ChokeClauseFuserService(self.policy.get("retrieval", {}))
        self.grounder = PressureGroundCheckService(self.policy.get("grounding", {}))
        self.ledger = RigCiteLedgerService(self.db, config_hash=initial_hash)
        self.evaluator = OffshoreRagEvalService()

        # Bind downstream caches to edition vault config_hash rotation
        self.vault.register_observer("wellctrl_acl_pruner", self.acl_pruner)
        self.vault.register_observer("ram_rev_resolver", self.rev_resolver)
        self.vault.register_observer("rig_cite_ledger", self.ledger)

    def _lookup_idempotent_replay(self, request_id: str) -> dict[str, Any] | None:
        """Return the stored response for a handled request_id, re-attaching its ledger entry."""
        conn = self.db.connect()
        try:
            row = conn.execute(
                """
                SELECT r.response_json AS response_json, l.*
                FROM rag_idempotent_requests r
                JOIN cite_ledger l ON l.seq_no = r.seq_no
                WHERE r.request_id = ?
                """,
                (request_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        response = json.loads(str(row["response_json"]))
        response["idempotent_replay"] = True
        response["request_id"] = request_id
        response["ledger_entry"] = {
            "seq_no": int(row["seq_no"]),
            "entry_id": str(row["entry_id"]),
            "created_at_utc": str(row["created_at_utc"]),
            "config_hash": str(row["config_hash"]),
            "verdict_type": str(row["verdict_type"]),
            "role_code": str(row["role_code"]),
            "prev_hash": str(row["prev_hash"]),
            "entry_hash": str(row["entry_hash"]),
            "payload": json.loads(str(row["payload_json"])),
        }
        return response

    def _record_verdict(
        self,
        verdict_type: str,
        role_code: str,
        payload: dict[str, Any],
        config_hash: str,
        response_snapshot: dict[str, Any],
        record_ledger: bool,
        request_id: str | None,
    ):
        """Append a ledger verdict, honoring an idempotency key when the caller supplied one."""
        if not record_ledger:
            return None
        if request_id is None:
            return self.ledger.append_entry(
                verdict_type=verdict_type,
                role_code=role_code,
                payload=payload,
                config_hash=config_hash,
            )
        return self.ledger.append_entry_idempotent(
            request_id=request_id,
            verdict_type=verdict_type,
            role_code=role_code,
            payload=payload,
            response_snapshot=response_snapshot,
            config_hash=config_hash,
        ).entry

    def ask_dialog(
        self,
        role: str,
        turns: Sequence[dict[str, Any] | str],
        cert_valid: bool = True,
        cert_revoked: bool = False,
        as_of_utc: str = "2026-06-15T08:00:00Z",
        top_k: int | None = None,
        record_ledger: bool = True,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute full conversational BOP SOP retrieval, grounding, and ledger audit.

        When ``request_id`` is supplied, the ledger write is idempotent: retries carrying the same
        key replay the original verdict/response instead of appending another audit conclusion.
        """
        if record_ledger and request_id is not None:
            replay = self._lookup_idempotent_replay(request_id)
            if replay is not None:
                return replay

        lexed = self.lexer.lex_dialog(turns)
        state = self.vault.get_state()
        all_clauses = self.vault.get_all_clauses()

        acl_res = self.acl_pruner.prune_clauses(
            role=role,
            clauses=all_clauses,
            cert_valid=cert_valid,
            cert_revoked=cert_revoked,
            config_hash=state.config_hash,
        )

        # Check whether requested BOP equipment scope is explicitly blocked by ACL
        requested_scopes = {
            EQUIPMENT_TO_SCOPE[eq] for eq in lexed.active_equipments if eq in EQUIPMENT_TO_SCOPE
        }
        blocked_by_scope = [
            b for b in acl_res.blocked_clauses if b.scope in requested_scopes
        ]
        pressure_exceeded = any(
            psi > acl_res.credential.max_pressure_psi for psi in lexed.pressure_mentions_psi
        )

        acl_denied = len(acl_res.permitted_clauses) == 0 or bool(blocked_by_scope) or pressure_exceeded
        acl_reason = acl_res.empty_pool_reason
        if blocked_by_scope:
            acl_reason = blocked_by_scope[0].reason_code
        elif pressure_exceeded and not acl_reason:
            acl_reason = "ACL_PRESSURE_LIMIT_EXCEEDED"

        if acl_denied:
            grounding = self.grounder.verify_grounding(
                cited_clauses=(),
                logits=(),
                acl_denied=True,
                acl_reason=acl_reason or "ACL_DENIED",
            )
            response = {
                "config_hash": state.config_hash,
                "edition_version": state.current_version,
                "dialog": lexed.to_dict(),
                "acl": acl_res.to_dict(),
                "revisions": None,
                "retrieval": {"hits": [], "pool_size": len(acl_res.permitted_clauses), "status": "ACL_BLOCKED"},
                "grounding": grounding.to_dict(),
                "ledger_entry": None,
                "idempotent_replay": False,
                "request_id": request_id,
            }
            ledger_entry = self._record_verdict(
                verdict_type="ACL_DENIED",
                role_code=acl_res.credential.role_code,
                payload={
                    "reason": grounding.refusal_reason,
                    "requested_scopes": sorted(requested_scopes),
                    "query": lexed.merged_query_text[:160],
                },
                config_hash=state.config_hash,
                response_snapshot=response,
                record_ledger=record_ledger,
                request_id=request_id,
            )
            if ledger_entry is not None:
                response["ledger_entry"] = ledger_entry.to_dict()
            return response

        rev_res = self.rev_resolver.resolve_revisions(
            clauses=acl_res.permitted_clauses,
            as_of_utc=as_of_utc,
            config_hash=state.config_hash,
        )

        retrieval = self.fuser.retrieve_single(
            query_text=lexed.merged_query_text,
            clauses=rev_res.active_clauses,
            top_k=top_k,
        )

        active_by_id = {str(c["clause_id"]): c for c in rev_res.active_clauses}
        cited_clauses = [active_by_id[h.clause_id] for h in retrieval.hits if h.clause_id in active_by_id]
        evidence_scores = [(h.bm25_score, h.vector_cosine) for h in retrieval.hits]

        # Clause-level coverage: every recalled SOP clause the request depends on must be grounded.
        # If any required clause cannot be substantiated, the grounder holds the partial sheet.
        required_clause_ids = [str(c["clause_id"]) for c in cited_clauses]

        grounding = self.grounder.verify_grounding(
            cited_clauses=cited_clauses,
            logits=retrieval.all_logits,
            acl_denied=False,
            evidence_scores=evidence_scores,
            required_clause_ids=required_clause_ids,
        )

        verdict_type = "CHECKLIST_ISSUED" if not grounding.refused else (
            "OOD_REFUSED" if grounding.refusal_reason == "LOW_EVIDENCE_OOD" else "UNGROUNDED_REFUSED"
        )
        response = {
            "config_hash": state.config_hash,
            "edition_version": state.current_version,
            "dialog": lexed.to_dict(),
            "acl": acl_res.to_dict(),
            "revisions": rev_res.to_dict(),
            "retrieval": retrieval.to_dict(),
            "grounding": grounding.to_dict(),
            "ledger_entry": None,
            "idempotent_replay": False,
            "request_id": request_id,
        }
        ledger_entry = self._record_verdict(
            verdict_type=verdict_type,
            role_code=acl_res.credential.role_code,
            payload={
                "cited_clause_ids": list(grounding.cited_clause_ids),
                "refused": grounding.refused,
                "refusal_reason": grounding.refusal_reason,
                "hold_status": grounding.hold_status,
                "coverage_ratio": round(grounding.coverage_ratio, 6),
                "free_energy": round(grounding.calibration.free_energy, 6),
            },
            config_hash=state.config_hash,
            response_snapshot=response,
            record_ledger=record_ledger,
            request_id=request_id,
        )
        if ledger_entry is not None:
            response["ledger_entry"] = ledger_entry.to_dict()
        return response

    def prune_acl(
        self,
        role: str,
        cert_valid: bool = True,
        cert_revoked: bool = False,
        clauses: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run pre-retrieval ACL pruning on provided clauses or active vault inventory."""
        state = self.vault.get_state()
        target_clauses = list(clauses) if clauses is not None else self.vault.get_all_clauses()
        res = self.acl_pruner.prune_clauses(
            role=role,
            clauses=target_clauses,
            cert_valid=cert_valid,
            cert_revoked=cert_revoked,
            config_hash=state.config_hash,
        )
        return res.to_dict()

    def ground_checklist(
        self,
        cited_clauses: Sequence[dict[str, Any]],
        logits: Sequence[float],
        proposed_sentences: Sequence[dict[str, str] | str] | None = None,
        acl_denied: bool = False,
        acl_reason: str = "",
    ) -> dict[str, Any]:
        """Run sentence-level grounding verification and shifted Softmax OOD gate."""
        res = self.grounder.verify_grounding(
            cited_clauses=cited_clauses,
            logits=logits,
            proposed_sentences=proposed_sentences,
            acl_denied=acl_denied,
            acl_reason=acl_reason,
        )
        return res.to_dict()

    def evaluate_suite(
        self,
        cases: Sequence[EvalCaseInput | dict[str, Any]] | None = None,
        k: int = 3,
        eval_suite_id: str = "OFFSHORE-BOP-EVAL-2026Q2",
    ) -> dict[str, Any]:
        """Run offline RAG evaluation across normal, ACL-empty, and empty-relevant cases."""
        if cases is None:
            sample_path = default_project_root() / "sample_data" / "offshore_eval_cases.json"
            raw_suite = json.loads(sample_path.read_text(encoding="utf-8"))
            cases = raw_suite["cases"]
            eval_suite_id = str(raw_suite.get("eval_suite_id", eval_suite_id))
            k = int(raw_suite.get("k", k))

        def _run_case(case: EvalCaseInput) -> dict[str, Any]:
            outcome = self.ask_dialog(
                role=case.role,
                turns=list(case.turns),
                cert_valid=case.cert_valid,
                as_of_utc=case.as_of_utc,
                top_k=k,
                record_ledger=False,
            )
            hits = outcome["retrieval"].get("hits", [])
            return {
                "retrieved_ids": [h["clause_id"] for h in hits],
                "permitted_pool_size": outcome["acl"]["stats"]["permitted_count"],
                "refused": outcome["grounding"]["refused"],
                "faithfulness_score": outcome["grounding"]["faithfulness_score"],
            }

        report = self.evaluator.evaluate_suite(
            cases=cases,
            pipeline_runner=_run_case,
            k=k,
            eval_suite_id=eval_suite_id,
        )
        return report.to_dict()

    def run_demo(self) -> dict[str, Any]:
        """Run standard offshore BOP dialog retrieval, grounding, ledger verification, and eval."""
        root = default_project_root()
        dialogs = json.loads((root / "sample_data" / "bop_dialogs_dirty.json").read_text(encoding="utf-8"))
        primary_dlg = dialogs["dialog_batches"][0]
        primary_res = self.ask_dialog(
            role=primary_dlg["role"],
            turns=primary_dlg["turns"],
            cert_valid=primary_dlg["cert_valid"],
            as_of_utc=primary_dlg["as_of_utc"],
        )
        rov_dlg = dialogs["dialog_batches"][2]
        rov_res = self.ask_dialog(
            role=rov_dlg["role"],
            turns=rov_dlg["turns"],
            cert_valid=rov_dlg["cert_valid"],
            as_of_utc=rov_dlg["as_of_utc"],
        )
        eval_res = self.evaluate_suite()
        chain = self.ledger.verify_chain()
        exported = self.ledger.export_atomic_json(self.ledger_export_path)
        return {
            "mode": "demo",
            "primary_dialog": primary_res,
            "rov_dialog": rov_res,
            "eval_summary": {
                "status": eval_res["status"],
                "mean_recall_at_k": eval_res["mean_recall_at_k"],
                "mean_mrr": eval_res["mean_mrr"],
                "refusal_accuracy": eval_res["refusal_accuracy"],
            },
            "ledger_summary": chain.to_dict(include_entries=False),
            "ledger_export_path": str(exported),
        }

    def run_degraded(self) -> dict[str, Any]:
        """Exercise dirty/degraded scenarios: ACL denial, OOD refusal, revision cycle/window, stale lock."""
        root = default_project_root()
        dialogs = json.loads((root / "sample_data" / "bop_dialogs_dirty.json").read_text(encoding="utf-8"))
        revs = json.loads((root / "sample_data" / "bop_revisions_dirty.json").read_text(encoding="utf-8"))

        driller_bsr = self.ask_dialog(
            role=dialogs["dialog_batches"][1]["role"],
            turns=dialogs["dialog_batches"][1]["turns"],
            cert_valid=True,
            as_of_utc=dialogs["dialog_batches"][1]["as_of_utc"],
        )
        trainee_ood = self.ask_dialog(
            role=dialogs["dialog_batches"][3]["role"],
            turns=dialogs["dialog_batches"][3]["turns"],
            cert_valid=True,
            as_of_utc=dialogs["dialog_batches"][3]["as_of_utc"],
        )

        cycle_error = ""
        try:
            self.rev_resolver.resolve_revisions(
                clauses=revs["scenarios"][0]["clauses"],
                as_of_utc=revs["scenarios"][0]["as_of_utc"],
            )
        except RevisionCycleError as exc:
            cycle_error = f"{exc.code}: {' -> '.join(exc.cycle_path)}"

        boundary_res = self.rev_resolver.resolve_revisions(
            clauses=revs["scenarios"][1]["clauses"],
            as_of_utc=revs["scenarios"][1]["as_of_utc"],
        )

        stale_error = ""
        try:
            self.vault.publish_edition(
                edition_id="BOP-STALE-TEST",
                clauses=self.seed_bundle["clauses"][:1],
                expected_version=0,
            )
        except StaleEditionError as exc:
            stale_error = f"{exc.code}: expected={exc.expected_version}, actual={exc.actual_version}"

        return {
            "mode": "degraded",
            "acl_restricted_refusal": {
                "refused": driller_bsr["grounding"]["refused"],
                "reason": driller_bsr["grounding"]["refusal_reason"],
            },
            "ood_refusal": {
                "refused": trainee_ood["grounding"]["refused"],
                "reason": trainee_ood["grounding"]["refusal_reason"],
                "free_energy": trainee_ood["grounding"]["calibration"]["free_energy"],
            },
            "revision_cycle_caught": cycle_error,
            "half_open_boundary_and_overlap": boundary_res.to_dict(),
            "stale_edition_rejected": stale_error,
        }


DomainException = (
    DialogLexerError,
    AclValidationError,
    RevisionCycleError,
    RevisionWindowError,
    ClauseFuserError,
    GroundingCheckError,
    StaleEditionError,
    VaultValidationError,
    LedgerIntegrityError,
    RagEvalError,
)
