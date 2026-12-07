"""Approval conditions, snapshot and comparison.

Tool-agnostic: callers supply the explicit dependency set (see
tools/crm_dependencies.py for the CRM one). Only fields named in a condition
are checked, so a change to an unrelated field never voids approval.

A Condition is one approved fact the action relies on:
  - ("status", "==", "active")  equality field: must not change at all
  - ("seats",  "<=", 20)        predicate field: may move, but must stay in bound

An equality condition can also carry two narrow, opt-in exceptions (only the
`canonical` policy sets them; see guardrail/policy.py):
  - canonicalize: compare canonical forms, for a field whose different spellings
    provably name the same fact (default: identity, i.e. exact comparison)
  - converges_to: the value the action itself writes to this field. If the
    field already holds exactly that value, the action is a no-op on it.
"""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypedDict, Union

OPS = ("==", "<=", ">=")


def identity(value: Any) -> Any:
    return value


class _NoTarget:
    def __repr__(self) -> str:
        return "NO_TARGET"


NO_TARGET: Any = _NoTarget()   # converges_to for a field the action does not write


class CannotRederive(ValueError):
    """A receipt names a rule this code cannot reproduce exactly.

    Raised instead of silently re-deriving an approval under different rules.
    """


# Canonicalizers that receipts can name, by function name. A receipt records the
# name and rule_version(); re-deriving it needs the same name and version here.
_CANONICALIZERS: Dict[str, Callable[[Any], Any]] = {}
# Each rule's contract: pairs of values that name different facts, which the
# rule must never fold together. The fold audit checks every rule that fired.
_DISTINCT: Dict[str, Tuple[Tuple[Any, Any], ...]] = {}


def register_canonicalizer(fn: Optional[Callable[[Any], Any]] = None, *,
                           distinct: Sequence[Tuple[Any, Any]] = ()):
    """Make a canonicalizer re-derivable from receipts and auditable.

    Usable as @register_canonicalizer or @register_canonicalizer(distinct=[...]).
    """
    def register(f: Callable[[Any], Any]) -> Callable[[Any], Any]:
        _CANONICALIZERS[f.__name__] = f
        _DISTINCT[f.__name__] = tuple(distinct)
        return f
    return register(fn) if fn is not None else register


def registered_rule(name: str) -> Optional[Tuple[Callable[[Any], Any], Tuple[Tuple[Any, Any], ...]]]:
    """A registered canonicalizer and its contract, or None."""
    if name not in _CANONICALIZERS:
        return None
    return _CANONICALIZERS[name], _DISTINCT.get(name, ())


def rule_version(fn: Callable[[Any], Any]) -> str:
    """A hash of the rule's source, so any edit to the rule gives a new version."""
    try:
        source = inspect.getsource(fn)
    except (OSError, TypeError):   # built-ins have no Python source
        source = f"{getattr(fn, '__module__', '')}.{getattr(fn, '__qualname__', repr(fn))}"
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


class Verdict(TypedDict, total=False):
    # True when any dependency moved outside its approved limit. For an
    # equality field that means any change at all.
    changed: bool
    changed_fields: List[str]
    # field -> {"approved": value or bound, "current": value at recheck}
    # plus "op" for bound conditions, and "absent": True when the field is gone
    # from the record (so "current": None then means absent, not a stored null).
    diffs: Dict[str, Dict[str, Any]]
    # Present only when an equality field differs but was accepted:
    # field -> {"approved", "current", "as": "canonical" | "converged"},
    # plus "rule" (the canonicalizer's name) for a canonical fold.
    accepted: Dict[str, Dict[str, Any]]


@dataclass(frozen=True)
class Condition:
    field: str
    op: str
    value: Any
    canonicalize: Callable[[Any], Any] = identity
    converges_to: Any = NO_TARGET

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError(f"unknown condition operator {self.op!r}")
        if self.op != "==" and (self.canonicalize is not identity or self.converges_to is not NO_TARGET):
            raise ValueError("canonicalize and converges_to apply to equality conditions only")

    def holds(self, current: Any) -> bool:
        return self.holds_as(current) is not None

    def holds_as(self, current: Any) -> Optional[str]:
        """How the condition holds ("equal", "canonical", "converged", "in_bound"), or None."""
        if current is _MISSING:
            return None
        if self.op != "==":
            # Bounds only apply to numbers; anything else fails closed.
            if not (_is_number(current) and _is_number(self.value)):
                return None
            ok = current <= self.value if self.op == "<=" else current >= self.value
            return "in_bound" if ok else None
        if _strictly_equal(self.value, current):
            return "equal"
        canon = self.canonicalize
        if canon is not identity and _strictly_equal(canon(self.value), canon(current)):
            return "canonical"
        # Convergence: the field moved, but to exactly what this action would
        # write. The state after the action is identical either way, so nothing
        # the agent decided on is lost. Policies only set converges_to on fields
        # the action writes, so this can never excuse a change to a fact the
        # action merely relies on (status, balance, opt-in...). Compared raw, not
        # canonicalised: a value that only canon-matches the write target would
        # still be changed by the write, so it is not a no-op.
        if self.converges_to is not NO_TARGET and _strictly_equal(self.converges_to, current):
            return "converged"
        return None

    def to_dict(self) -> Dict[str, Any]:
        d = {"field": self.field, "op": self.op, "value": self.value}
        # Always recorded: "identity" means no canonicalisation applied, so a
        # receipt without the key is one that predates it.
        d["canonicalize"] = self.canonicalize.__name__
        if self.canonicalize is not identity:
            d["canonicalize_version"] = rule_version(self.canonicalize)
        if self.converges_to is not NO_TARGET:
            d["converges_to"] = self.converges_to
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Condition":
        """Rebuild a condition from a receipt (the output of to_dict).

        Fails closed with CannotRederive if the receipt names a canonicalizer
        that is not registered, records a version (or none) that differs from
        the registered rule's, or predates the canonicalize field (so it cannot
        say whether a rule applied).
        """
        if "canonicalize" not in d:
            raise CannotRederive(f"cannot re-derive: receipt for {d.get('field')!r} predates the "
                                 f"canonicalize field, so it does not say whether a rule applied")
        canon = identity
        if d["canonicalize"] != "identity":
            name = d["canonicalize"]
            fn = _CANONICALIZERS.get(name)
            if fn is None:
                raise CannotRederive(f"cannot re-derive: canonicalizer {name!r} is not registered")
            recorded, registered = d.get("canonicalize_version"), rule_version(fn)
            if recorded != registered:
                raise CannotRederive(f"cannot re-derive: receipt recorded {name!r} version {recorded!r}, "
                                     f"registered version is {registered!r}")
            canon = fn
        return cls(d["field"], d["op"], d["value"], canon, d.get("converges_to", NO_TARGET))


def take_snapshot(record: Dict[str, Any], dependency_fields: Iterable[str]) -> Dict[str, Any]:
    """Copy just the dependency fields out of a record."""
    fields = list(dependency_fields)
    if not fields:
        raise ValueError("dependency set must be explicit and non-empty")
    missing = [f for f in fields if f not in record]
    if missing:
        raise KeyError(f"record is missing dependency fields: {missing}")
    return {f: record[f] for f in fields}


def evaluate(conditions: Iterable[Union[Condition, Dict[str, Any]]],
             current_record: Dict[str, Any]) -> Verdict:
    """Check every approved condition against the current record.

    A dependency field that has disappeared from the current record counts as
    changed. Equality is strict on type: 5 and "5" are different values.

    Conditions may also be receipts (to_dict output). They are re-derived first,
    all of them before any is checked; a receipt whose rule version no longer
    matches raises CannotRederive rather than being checked under new rules.
    """
    conditions = [c if isinstance(c, Condition) else Condition.from_dict(c) for c in conditions]
    changed_fields: List[str] = []
    diffs: Dict[str, Dict[str, Any]] = {}
    accepted: Dict[str, Dict[str, Any]] = {}
    for cond in conditions:
        current_value = current_record.get(cond.field, _MISSING)
        how = cond.holds_as(current_value)
        if how is None:
            changed_fields.append(cond.field)
            diff = {
                "approved": cond.value,
                "current": None if current_value is _MISSING else current_value,
            }
            if current_value is _MISSING:
                diff["absent"] = True
            if cond.op != "==":
                diff["op"] = cond.op
            diffs[cond.field] = diff
        elif how in ("canonical", "converged"):
            accepted[cond.field] = {"approved": cond.value, "current": current_value, "as": how}
            if how == "canonical":
                # Every fold that decides an outcome names the rule that made it.
                accepted[cond.field]["rule"] = cond.canonicalize.__name__
    verdict = Verdict(changed=bool(changed_fields), changed_fields=changed_fields, diffs=diffs)
    if accepted:
        verdict["accepted"] = accepted
    return verdict


def compare(approved: Dict[str, Any], current_record: Dict[str, Any]) -> Verdict:
    """Strict equality over exactly the approved snapshot's fields."""
    return evaluate([Condition(f, "==", v) for f, v in approved.items()], current_record)


_MISSING = object()


def _strictly_equal(a: Any, b: Any) -> bool:
    # `==` alone would treat 1 == 1.0 == True as equal.
    return type(a) is type(b) and a == b


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)
