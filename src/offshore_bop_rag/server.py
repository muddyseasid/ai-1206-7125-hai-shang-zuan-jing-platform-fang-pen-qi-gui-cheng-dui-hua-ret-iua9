"""Standard-library ThreadingHTTPServer JSON API for offshore BOP RAG."""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from offshore_bop_rag.bop_coordinator import DomainException, OffshoreBopCoordinator
from offshore_bop_rag.offshore_edition_vault import StaleEditionError
from offshore_bop_rag.rig_cite_ledger import IdempotencyConflictError


ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active config_hash check"},
    {"method": "GET", "path": "/routes", "summary": "API route manifest"},
    {"method": "POST", "path": "/api/rag/ask", "summary": "Run multi-turn BOP SOP retrieval and grounding"},
    {"method": "POST", "path": "/api/rag/acl-prune", "summary": "Pre-retrieval well-control ACL pruning"},
    {"method": "POST", "path": "/api/rag/ground", "summary": "Sentence citation grounding and OOD free-energy gate"},
    {"method": "GET", "path": "/api/editions/state", "summary": "Inspect SQLite WAL SOP editions and config_hash"},
    {"method": "POST", "path": "/api/editions/publish", "summary": "Optimistic-lock publish new SOP edition"},
    {"method": "POST", "path": "/api/editions/revoke", "summary": "Optimistic-lock revoke SOP edition"},
    {"method": "POST", "path": "/api/eval/rag", "summary": "Offline Recall@k, MRR, and faithfulness eval"},
    {"method": "GET", "path": "/api/ledger/chain", "summary": "Verify and inspect SHA-256 citation ledger"},
)


class BadRequestError(ValueError):
    """Raised when an HTTP request has malformed JSON, missing fields, or invalid types."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def create_handler_class(coordinator: OffshoreBopCoordinator) -> type[BaseHTTPRequestHandler]:
    """Bind coordinator instance into a ThreadingHTTPServer request handler class."""

    class OffshoreBopHttpHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise BadRequestError("MISSING_CONTENT_LENGTH", "POST body requires Content-Length")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise BadRequestError("INVALID_CONTENT_LENGTH", "Content-Length must be an integer") from exc
            if length <= 0 or length > 2_000_000:
                raise BadRequestError("INVALID_BODY_SIZE", "Request body must be between 1 and 2,000,000 bytes")
            raw_bytes = self.rfile.read(length)
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BadRequestError("MALFORMED_JSON", f"Invalid JSON payload: {exc}") from exc
            if not isinstance(parsed, dict):
                raise BadRequestError("JSON_OBJECT_REQUIRED", "JSON payload must be an object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                if path == "/healthz":
                    state = coordinator.vault.get_state()
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "service": "offshore_bop_rag",
                            "edition_version": state.current_version,
                            "config_hash": state.config_hash,
                        },
                    )
                elif path == "/routes":
                    self._send_json(200, {"routes": list(ROUTE_MANIFEST)})
                elif path == "/api/editions/state":
                    self._send_json(200, coordinator.vault.get_state().to_dict())
                elif path == "/api/ledger/chain":
                    summary = coordinator.ledger.verify_chain()
                    self._send_json(200, summary.to_dict(include_entries=True))
                else:
                    self._send_json(
                        400,
                        {"error": f"Unknown GET route: {path}", "code": "UNKNOWN_ROUTE"},
                    )
            except DomainException as exc:
                self._send_json(400, {"error": str(exc), "code": getattr(exc, "code", "DOMAIN_ERROR")})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                if path not in {
                    "/api/rag/ask",
                    "/api/rag/acl-prune",
                    "/api/rag/ground",
                    "/api/editions/publish",
                    "/api/editions/revoke",
                    "/api/eval/rag",
                }:
                    self._send_json(400, {"error": f"Unknown POST route: {path}", "code": "UNKNOWN_ROUTE"})
                    return

                body = self._read_json_body()
                if path == "/api/rag/ask":
                    role = body.get("role")
                    turns = body.get("turns")
                    if turns is None and isinstance(body.get("query"), str):
                        turns = [body["query"]]
                    if not isinstance(role, str) or not isinstance(turns, list):
                        raise BadRequestError("INVALID_ASK_PAYLOAD", "Requires string 'role' and list 'turns'")
                    result = coordinator.ask_dialog(
                        role=role,
                        turns=turns,
                        cert_valid=bool(body.get("cert_valid", True)),
                        cert_revoked=bool(body.get("cert_revoked", False)),
                        as_of_utc=str(body.get("as_of_utc", "2026-06-15T08:00:00Z")),
                        top_k=int(body["top_k"]) if "top_k" in body else None,
                        request_id=str(body["request_id"]) if body.get("request_id") else None,
                    )
                    self._send_json(200, result)

                elif path == "/api/rag/acl-prune":
                    role = body.get("role")
                    if not isinstance(role, str):
                        raise BadRequestError("INVALID_ACL_PAYLOAD", "Requires string 'role'")
                    clauses = body.get("clauses")
                    if clauses is not None and not isinstance(clauses, list):
                        raise BadRequestError("INVALID_CLAUSES", "'clauses' must be a list when provided")
                    result = coordinator.prune_acl(
                        role=role,
                        cert_valid=bool(body.get("cert_valid", True)),
                        cert_revoked=bool(body.get("cert_revoked", False)),
                        clauses=clauses,
                    )
                    self._send_json(200, result)

                elif path == "/api/rag/ground":
                    cited = body.get("cited_clauses")
                    logits = body.get("logits")
                    if not isinstance(cited, list) or not isinstance(logits, list):
                        raise BadRequestError("INVALID_GROUND_PAYLOAD", "Requires list 'cited_clauses' and list 'logits'")
                    result = coordinator.ground_checklist(
                        cited_clauses=cited,
                        logits=logits,
                        proposed_sentences=body.get("proposed_sentences"),
                        acl_denied=bool(body.get("acl_denied", False)),
                        acl_reason=str(body.get("acl_reason", "")),
                    )
                    self._send_json(200, result)

                elif path == "/api/editions/publish":
                    edition_id = body.get("edition_id")
                    clauses = body.get("clauses")
                    expected_version = body.get("expected_version")
                    if (
                        not isinstance(edition_id, str)
                        or not isinstance(clauses, list)
                        or isinstance(expected_version, bool)
                        or not isinstance(expected_version, int)
                    ):
                        raise BadRequestError(
                            "INVALID_PUBLISH_PAYLOAD",
                            "Requires string 'edition_id', list 'clauses', and int 'expected_version'",
                        )
                    state = coordinator.vault.publish_edition(
                        edition_id=edition_id,
                        clauses=clauses,
                        expected_version=expected_version,
                        effective_start_utc=str(body.get("effective_start_utc", "2026-01-01T00:00:00Z")),
                        effective_end_utc=body.get("effective_end_utc"),
                    )
                    self._send_json(200, state.to_dict())

                elif path == "/api/editions/revoke":
                    edition_id = body.get("edition_id")
                    expected_version = body.get("expected_version")
                    if (
                        not isinstance(edition_id, str)
                        or isinstance(expected_version, bool)
                        or not isinstance(expected_version, int)
                    ):
                        raise BadRequestError(
                            "INVALID_REVOKE_PAYLOAD",
                            "Requires string 'edition_id' and int 'expected_version'",
                        )
                    state = coordinator.vault.revoke_edition(
                        edition_id=edition_id,
                        expected_version=expected_version,
                        reason=str(body.get("reason", "API_REVOKED")),
                    )
                    self._send_json(200, state.to_dict())

                elif path == "/api/eval/rag":
                    cases = body.get("cases")
                    if cases is not None and not isinstance(cases, list):
                        raise BadRequestError("INVALID_EVAL_PAYLOAD", "'cases' must be a list when provided")
                    k = int(body.get("k", 3))
                    result = coordinator.evaluate_suite(
                        cases=cases,
                        k=k,
                        eval_suite_id=str(body.get("eval_suite_id", "OFFSHORE-BOP-API-EVAL")),
                    )
                    self._send_json(200, result)

            except BadRequestError as exc:
                self._send_json(400, {"error": exc.message, "code": exc.code})
            except IdempotencyConflictError as exc:
                self._send_json(409, {"error": str(exc), "code": exc.code})
            except StaleEditionError as exc:
                self._send_json(409, {"error": str(exc), "code": exc.code})
            except (DomainException, TypeError, ValueError) as exc:
                self._send_json(400, {"error": str(exc), "code": getattr(exc, "code", "INVALID_REQUEST")})

    return OffshoreBopHttpHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    coordinator: OffshoreBopCoordinator | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    coord = coordinator or OffshoreBopCoordinator()
    handler_cls = create_handler_class(coord)
    return ThreadingHTTPServer((host, port), handler_cls)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offshore BOP RAG HTTP JSON Server")
    parser.add_argument("--host", default=os.environ.get("OFFSHORE_BOP_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("OFFSHORE_BOP_PORT", "8000")))
    args = parser.parse_args()
    server = create_server(host=args.host, port=args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
