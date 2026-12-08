"""Pre-retrieval well-control certificate ACL pruner with priority arbitration and config_hash cache."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from offshore_bop_rag.wellctrl_acl_pruner.contracts import (
    ROLE_ALIASES,
    ROLE_MIN_RANK,
    AclDecisionRecord,
    AclPruneResult,
    AclRule,
    AclValidationError,
    WellControlCredential,
)


class WellCtrlAclPrunerService:
    """Enforces role & certificate ACL pruning before retrieval/scoring."""

    def __init__(self, policy: dict[str, Any], config_hash: str) -> None:
        self._roles_cfg: dict[str, dict[str, Any]] = dict(policy.get("acl_roles", {}))
        self._rules: list[AclRule] = self._parse_rules(policy.get("acl_rules", []))
        self._config_hash: str = config_hash
        self._cache: dict[tuple[str, str, bool, bool, str], AclPruneResult] = {}
        self._invalidation_count: int = 0

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_for_config(self, new_config_hash: str) -> None:
        """Clear cached ACL decisions when edition/policy config_hash rotates."""
        if new_config_hash != self._config_hash:
            self._cache.clear()
            self._config_hash = new_config_hash
            self._invalidation_count += 1

    def set_rules(self, rules: Sequence[AclRule | dict[str, Any]], config_hash: str | None = None) -> None:
        """Replace ACL rule table (order-independent) and reset cache."""
        self._rules = self._parse_rules(rules)
        self._cache.clear()
        if config_hash is not None:
            self._config_hash = config_hash

    def _parse_rules(self, raw_rules: Sequence[AclRule | dict[str, Any]]) -> list[AclRule]:
        parsed: list[AclRule] = []
        for item in raw_rules:
            if isinstance(item, AclRule):
                parsed.append(item)
                continue
            effect = str(item.get("effect", "")).lower()
            if effect not in {"allow", "deny"}:
                raise AclValidationError("INVALID_RULE_EFFECT", f"Unsupported rule effect: {effect!r}")
            parsed.append(
                AclRule(
                    rule_id=str(item["rule_id"]),
                    priority=int(item["priority"]),
                    effect=effect,
                    reason_code=str(item.get("reason_code", "ACL_RULE_MATCH")),
                    roles=tuple(str(r) for r in item.get("roles", ())),
                    scopes=tuple(str(s) for s in item.get("scopes", ("*",))),
                    condition=str(item.get("condition", "")),
                )
            )
        # Canonical deterministic order by explicit priority, deny-before-allow, rule_id
        parsed.sort(key=lambda r: r.sort_key())
        return parsed

    def resolve_credential(
        self,
        role: str,
        cert_valid: bool = True,
        cert_revoked: bool = False,
    ) -> WellControlCredential:
        """Validate and normalize role alias & certificate state."""
        if not isinstance(role, str) or not role.strip():
            raise AclValidationError("MISSING_ROLE", "Well-control role must be a non-empty string")
        key = role.strip().lower()
        canonical = ROLE_ALIASES.get(key)
        if canonical is None:
            raise AclValidationError("UNKNOWN_ROLE", f"Unrecognized offshore well-control role: {role!r}")

        cfg = self._roles_cfg.get(canonical, {})
        rank = int(cfg.get("rank", ROLE_MIN_RANK.get(canonical, 1)))
        label = str(cfg.get("label", canonical))
        max_psi = int(cfg.get("max_pressure_psi", 15000))
        return WellControlCredential(
            role_code=canonical,
            role_label=label,
            rank=rank,
            cert_valid=bool(cert_valid),
            cert_revoked=bool(cert_revoked),
            max_pressure_psi=max_psi,
        )

    def _rule_matches(
        self,
        rule: AclRule,
        cred: WellControlCredential,
        scope: str,
    ) -> bool:
        if rule.condition == "cert_expired":
            if cred.cert_valid:
                return False
        elif rule.condition == "cert_revoked":
            if not cred.cert_revoked:
                return False

        if rule.roles and cred.role_code not in rule.roles:
            return False
        if "*" not in rule.scopes and scope not in rule.scopes:
            return False
        return True

    def evaluate_clause(self, cred: WellControlCredential, clause: dict[str, Any]) -> AclDecisionRecord:
        """Arbitrate all matching ACL rules for a single SOP clause using explicit priority."""
        clause_id = str(clause["clause_id"])
        scope = str(clause.get("scope", "deck_general"))
        required_rank = int(clause.get("required_rank", 1))
        rated_psi = int(clause.get("rated_psi", 0))

        matched = [rule for rule in self._rules if self._rule_matches(rule, cred, scope)]
        matched_sorted = sorted(matched, key=lambda r: r.sort_key())
        matched_ids = tuple(r.rule_id for r in matched_sorted)

        effects_seen = {r.effect for r in matched_sorted}
        conflict_detected = len(effects_seen) > 1

        if not matched_sorted:
            return AclDecisionRecord(
                clause_id=clause_id,
                scope=scope,
                allowed=False,
                winning_rule_id="DEFAULT_DENY",
                reason_code="ACL_DEFAULT_DENY",
                matched_rule_ids=matched_ids,
                conflict_detected=False,
            )

        winner = matched_sorted[0]
        if winner.effect == "deny":
            return AclDecisionRecord(
                clause_id=clause_id,
                scope=scope,
                allowed=False,
                winning_rule_id=winner.rule_id,
                reason_code=winner.reason_code,
                matched_rule_ids=matched_ids,
                conflict_detected=conflict_detected,
            )

        # Even if scope rule allows, hard rank and pressure ceiling checks enforce defense-in-depth
        if cred.rank < required_rank:
            return AclDecisionRecord(
                clause_id=clause_id,
                scope=scope,
                allowed=False,
                winning_rule_id="RANK_CEILING_GUARD",
                reason_code="ACL_INSUFFICIENT_CERT_RANK",
                matched_rule_ids=matched_ids,
                conflict_detected=True,
            )
        if rated_psi > cred.max_pressure_psi:
            return AclDecisionRecord(
                clause_id=clause_id,
                scope=scope,
                allowed=False,
                winning_rule_id="PRESSURE_RATING_GUARD",
                reason_code="ACL_PRESSURE_LIMIT_EXCEEDED",
                matched_rule_ids=matched_ids,
                conflict_detected=True,
            )

        return AclDecisionRecord(
            clause_id=clause_id,
            scope=scope,
            allowed=True,
            winning_rule_id=winner.rule_id,
            reason_code=winner.reason_code,
            matched_rule_ids=matched_ids,
            conflict_detected=conflict_detected,
        )

    def _corpus_fingerprint(self, clauses: Sequence[dict[str, Any]]) -> str:
        ids = [(str(c.get("clause_id", "")), str(c.get("scope", "")), str(c.get("status", ""))) for c in clauses]
        raw = json.dumps(ids, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def prune_clauses(
        self,
        role: str,
        clauses: Sequence[dict[str, Any]],
        cert_valid: bool = True,
        cert_revoked: bool = False,
        config_hash: str | None = None,
    ) -> AclPruneResult:
        """Prune SOP clauses prior to retrieval and cache result against active config_hash."""
        if config_hash is not None and config_hash != self._config_hash:
            self.invalidate_for_config(config_hash)

        cred = self.resolve_credential(role=role, cert_valid=cert_valid, cert_revoked=cert_revoked)
        corpus_fp = self._corpus_fingerprint(clauses)
        cache_key = (self._config_hash, cred.role_code, cred.cert_valid, cred.cert_revoked, corpus_fp)

        cached = self._cache.get(cache_key)
        if cached is not None:
            return AclPruneResult(
                credential=cached.credential,
                config_hash=cached.config_hash,
                permitted_clauses=cached.permitted_clauses,
                blocked_clauses=cached.blocked_clauses,
                decisions=cached.decisions,
                cache_hit=True,
                empty_pool_reason=cached.empty_pool_reason,
                stats=dict(cached.stats),
            )

        permitted: list[dict[str, Any]] = []
        blocked: list[AclDecisionRecord] = []
        decisions: list[AclDecisionRecord] = []

        for clause in clauses:
            decision = self.evaluate_clause(cred, clause)
            decisions.append(decision)
            if decision.allowed:
                permitted.append(dict(clause))
            else:
                blocked.append(decision)

        empty_reason = ""
        if not permitted:
            if not cred.cert_valid:
                empty_reason = "ACL_CERT_EXPIRED"
            elif cred.cert_revoked:
                empty_reason = "ACL_CERT_REVOKED"
            else:
                empty_reason = "ACL_ALL_CLAUSES_RESTRICTED"

        result = AclPruneResult(
            credential=cred,
            config_hash=self._config_hash,
            permitted_clauses=tuple(permitted),
            blocked_clauses=tuple(blocked),
            decisions=tuple(decisions),
            cache_hit=False,
            empty_pool_reason=empty_reason,
            stats={
                "total_input": len(clauses),
                "permitted_count": len(permitted),
                "blocked_count": len(blocked),
                "conflict_count": sum(1 for d in decisions if d.conflict_detected),
            },
        )
        self._cache[cache_key] = result
        return result
