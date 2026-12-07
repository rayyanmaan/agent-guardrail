"""Receipts record which version of a rule they used, and are only re-derived under that version."""

import pytest

from agent.graph import ScriptedPlanner
from guardrail import recheck
from guardrail.ledger import Ledger
from guardrail.recheck import CannotRederive, Condition, evaluate, rule_version
from scenarios.benchmark import BY_KEY
from scenarios.mailer_benchmark import CONTACT
from scenarios.runner import run_scenario
from tools.mailer_dependencies import canonical_email
from tools.registry import TOOL_TYPES

EMAIL = Condition("recipient_email", "==", "Dana@Acme.example", canonical_email)
RECORD = {**CONTACT, "recipient_email": "dana@acme.example"}


def test_receipt_records_the_rule_name_and_version():
    d = EMAIL.to_dict()
    assert d["canonicalize"] == "canonical_email"
    assert d["canonicalize_version"] == rule_version(canonical_email)


def test_rule_version_changes_when_the_rule_changes():
    def fold(v):
        return v.lower()

    first = rule_version(fold)

    def fold(v):  # noqa: F811  same name, different behaviour
        return v.strip().lower()

    assert rule_version(fold) != first


# ---- match: a receipt re-derives to the same verdict -----------------------------------

@pytest.mark.parametrize("condition, current", [
    (EMAIL, RECORD),                                                           # accepted as canonical
    (Condition("opt_in_status", "==", "opted_in"), {"opt_in_status": "opted_out"}),
    (Condition("seats", "<=", 20), {"seats": 21}),
    (Condition("plan", "==", "starter", converges_to="growth"), {"plan": "growth"}),
])
def test_receipt_re_derives_to_the_same_verdict(condition, current):
    assert evaluate([condition.to_dict()], current) == evaluate([condition], current)


def test_a_real_ledger_receipt_re_derives(tmp_path):
    run_scenario(BY_KEY["mailer_email_case"], lambda s: ScriptedPlanner(s.script), str(tmp_path),
                 TOOL_TYPES, "canonical")
    ledger = Ledger(str(tmp_path / "mailer_email_case_canonical_ledger.sqlite"))
    receipt = [e for e in ledger.entries() if e["event"] == "approval"][0]["payload"]["conditions"]
    ledger.close()
    verdict = evaluate(receipt, RECORD)
    assert verdict["changed"] is False
    assert verdict["accepted"]["recipient_email"]["as"] == "canonical"


# ---- mismatch: fail closed, never re-derive under different rules -------------------------

def test_receipt_with_a_different_version_cannot_be_re_derived():
    receipt = {**EMAIL.to_dict(), "canonicalize_version": "0000000000000000"}
    with pytest.raises(CannotRederive, match="cannot re-derive"):
        evaluate([receipt], RECORD)


def test_receipt_without_a_version_cannot_be_re_derived():
    receipt = {k: v for k, v in EMAIL.to_dict().items() if k != "canonicalize_version"}
    with pytest.raises(CannotRederive):
        evaluate([receipt], RECORD)


def test_receipt_naming_an_unregistered_rule_cannot_be_re_derived():
    receipt = {**EMAIL.to_dict(), "canonicalize": "fold_everything"}
    with pytest.raises(CannotRederive, match="not registered"):
        evaluate([receipt], RECORD)


def test_rule_changed_after_the_receipt_was_written(monkeypatch):
    receipt = EMAIL.to_dict()

    def canonical_email(value):  # same name, new behaviour (also folds dots)
        return value.strip().lower().replace(".", "") if isinstance(value, str) else value

    monkeypatch.setitem(recheck._CANONICALIZERS, "canonical_email", canonical_email)
    with pytest.raises(CannotRederive):
        evaluate([receipt], RECORD)


def test_one_bad_receipt_stops_the_whole_re_derivation():
    good = Condition("opt_in_status", "==", "opted_in").to_dict()
    bad = {**EMAIL.to_dict(), "canonicalize_version": "stale"}
    with pytest.raises(CannotRederive):
        evaluate([good, bad], RECORD)
