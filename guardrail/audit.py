"""Which-rule-fired audit for canonicalisation folds.

A canonical fold decides an outcome: a field that moved is accepted as the same
fact. So every fold must be accounted for. For one run, from its approval and
recheck ledger payloads, this lists each fold that fired and flags:

  - a fold that does not name its rule;
  - a rule that fired but was not declared at approval (the rules that fired
    must be a subset of the declared ones);
  - a rule that is not registered, or that does not actually fold the two values;
  - a rule that folds a pair of values its own contract keeps distinct.

A clean audit has folds and no problems. The audit is only useful if it flags
a defect planted on purpose; tests/test_fold_audit.py plants one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from guardrail.recheck import registered_rule


@dataclass
class FoldAudit:
    folds: List[Dict[str, Any]] = field(default_factory=list)   # {field, rule, approved, current}
    problems: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def declared_rules(approval: Dict[str, Any]) -> List[str]:
    """Canonicalizers the approval declared, in condition order."""
    return [c["canonicalize"] for c in approval.get("conditions", [])
            if c.get("canonicalize") not in (None, "identity")]


def audit_folds(approval: Dict[str, Any], recheck: Dict[str, Any]) -> FoldAudit:
    audit = FoldAudit()
    declared = set(declared_rules(approval))
    accepted = (recheck.get("verdict") or {}).get("accepted") or {}
    for name, a in accepted.items():
        if a.get("as") != "canonical":
            continue
        rule = a.get("rule")
        audit.folds.append({"field": name, "rule": rule, "approved": a["approved"], "current": a["current"]})
        if not rule:
            audit.problems.append(f"{name}: fold does not name its rule")
            continue
        if rule not in declared:
            audit.problems.append(f"{name}: rule {rule} fired but was not declared at approval")
        registered = registered_rule(rule)
        if registered is None:
            audit.problems.append(f"{name}: rule {rule} is not registered, so its fold cannot be checked")
            continue
        fn, distinct = registered
        if fn(a["approved"]) != fn(a["current"]):
            audit.problems.append(f"{name}: rule {rule} does not fold {a['approved']!r} and {a['current']!r} "
                                  f"together, but the recheck accepted them")
        for x, y in distinct:
            if fn(x) == fn(y):
                audit.problems.append(f"{name}: rule {rule} folds {x!r} and {y!r}, which its contract "
                                      f"keeps distinct")
    return audit


def audit_ledger_run(entries: List[Dict[str, Any]]) -> FoldAudit:
    """Audit one run's ledger entries (needs its approval and recheck)."""
    approval = next((e["payload"] for e in entries if e["event"] == "approval"), None)
    recheck = next((e["payload"] for e in entries if e["event"] == "recheck"), None)
    if approval is None or recheck is None:
        return FoldAudit()
    return audit_folds(approval, recheck)
