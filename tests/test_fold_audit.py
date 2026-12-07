"""Which-rule-fired audit: every fold names its rule, fired rules are declared, and a
deliberately planted wrong fold is flagged. If the planted defect is not flagged,
the audit is broken."""

import pytest
from langchain_core.messages import HumanMessage

from agent.graph import ScriptedPlanner, build_graph
from guardrail import recheck
from guardrail.audit import audit_folds, audit_ledger_run
from guardrail.ledger import Ledger
from guardrail.policy import Equality
from guardrail.recheck import Condition, evaluate, register_canonicalizer
from scenarios.benchmark import BY_KEY
from scenarios.explain import explain_ledger
from scenarios.mailer_benchmark import CONTACT, SEND, send_script
from scenarios.runner import run_scenario
from tools.mailer_dependencies import EMAIL_DISTINCT, canonical_email
from tools.mailer_tool import MailerTool
from tools.mock_mailer import MockMailer
from tools.registry import TOOL_TYPES


def approval_with(*rules):
    return {"conditions": [{"field": "recipient_email", "op": "==", "value": "Dana@Acme.example",
                            **({"canonicalize": r} if r else {})} for r in rules]}


def recheck_with(**fold):
    return {"verdict": {"changed": False, "changed_fields": [], "diffs": {}, "accepted": {
        "recipient_email": {"approved": "Dana@Acme.example", "current": "dana@acme.example",
                            "as": "canonical", **fold}}}}


# ---- every fold names its rule --------------------------------------------------------

def test_a_canonical_fold_names_its_rule():
    c = Condition("recipient_email", "==", "Dana@Acme.example", canonical_email)
    verdict = evaluate([c], {"recipient_email": "dana@acme.example"})
    assert verdict["accepted"]["recipient_email"]["rule"] == "canonical_email"


def test_convergence_is_not_a_fold_and_names_no_rule():
    c = Condition("plan", "==", "starter", converges_to="growth")
    accepted = evaluate([c], {"plan": "growth"})["accepted"]["plan"]
    assert accepted["as"] == "converged" and "rule" not in accepted


def test_a_real_run_audits_clean(tmp_path):
    run_scenario(BY_KEY["mailer_email_case"], lambda s: ScriptedPlanner(s.script), str(tmp_path),
                 TOOL_TYPES, "canonical")
    ledger = Ledger(str(tmp_path / "mailer_email_case_canonical_ledger.sqlite"))
    audit = audit_ledger_run(ledger.entries())
    ledger.close()
    assert audit.ok and [f["rule"] for f in audit.folds] == ["canonical_email"]


def test_the_registered_email_rule_keeps_its_contract():
    assert all(canonical_email(x) != canonical_email(y) for x, y in EMAIL_DISTINCT)


# ---- fired rules must be a subset of the declared ones --------------------------------------

def test_a_declared_rule_that_fired_is_clean():
    assert audit_folds(approval_with("canonical_email"), recheck_with(rule="canonical_email")).ok


def test_a_rule_firing_outside_the_declared_list_is_flagged():
    audit = audit_folds(approval_with(None), recheck_with(rule="canonical_email"))
    assert any("not declared at approval" in p for p in audit.problems)


def test_a_fold_without_a_rule_name_is_flagged():
    audit = audit_folds(approval_with("canonical_email"), recheck_with())
    assert any("does not name its rule" in p for p in audit.problems)


def test_an_unregistered_rule_is_flagged():
    audit = audit_folds(approval_with("mystery_fold"), recheck_with(rule="mystery_fold"))
    assert any("not registered" in p for p in audit.problems)


def test_a_fold_the_registered_rule_would_not_make_is_flagged():
    audit = audit_folds(approval_with("canonical_email"),
                        {"verdict": {"accepted": {"recipient_email": {
                            "approved": "dana@acme.example", "current": "bob@acme.example",
                            "as": "canonical", "rule": "canonical_email"}}}})
    assert any("does not fold" in p for p in audit.problems)


# ---- the planted wrong fold -------------------------------------------------------------------

def planted_email_fold(value):
    """DELIBERATELY WRONG: also strips dots, so d.ana@ and dana@ (different mailboxes) fold together."""
    return value.strip().lower().replace(".", "") if isinstance(value, str) else value


@pytest.fixture
def planted(monkeypatch):
    # Registered with the real email rule's contract, as a buggy implementation would be.
    monkeypatch.setattr(recheck, "_CANONICALIZERS", dict(recheck._CANONICALIZERS))
    monkeypatch.setattr(recheck, "_DISTINCT", dict(recheck._DISTINCT))
    register_canonicalizer(planted_email_fold, distinct=EMAIL_DISTINCT)
    return planted_email_fold


class PlantedMailerTool(MailerTool):
    def dependencies(self, action):
        return (Equality("recipient_email", planted_email_fold), Equality("opt_in_status"))


def run_with_planted_fold(tmp_path, before, after):
    mailer = MockMailer(str(tmp_path / "mailer.sqlite"))
    mailer.seed({**CONTACT, "recipient_email": before})
    ledger = Ledger(str(tmp_path / "ledger.sqlite"))
    graph = build_graph(ScriptedPlanner(send_script(**SEND)), [PlantedMailerTool(mailer)], ledger, policy="canonical")
    config = {"configurable": {"thread_id": "t"}}
    graph.invoke({"messages": [HumanMessage("send")], "run_id": "t", "plan_id": "t"}, config)
    mailer.mutate_out_of_band(CONTACT["id"], recipient_email=after)   # a different mailbox now
    state = graph.invoke(None, config)
    entries = ledger.entries()
    mailer.close()
    ledger.close()
    return state, entries


def test_planted_wrong_fold_is_flagged_by_the_audit(planted, tmp_path):
    state, entries = run_with_planted_fold(tmp_path, "dana.ortiz@acme.example", "danaortiz@acme.example")
    # The planted fold makes the guardrail wrongly accept a different mailbox...
    assert state["outcome"] == "allowed"
    audit = audit_ledger_run(entries)
    assert [f["rule"] for f in audit.folds] == ["planted_email_fold"]
    # ...and the audit must say so: the rule breaks its own contract.
    assert not audit.ok
    assert any("planted_email_fold folds" in p and "keeps distinct" in p for p in audit.problems)


def test_planted_wrong_fold_shows_in_the_explain_dump(planted, tmp_path):
    _, entries = run_with_planted_fold(tmp_path, "dana.ortiz@acme.example", "danaortiz@acme.example")
    out = "\n".join(explain_ledger(entries, chain_ok=True))
    assert "accepted as canonical by planted_email_fold" in out
    assert "PROBLEM:" in out and "keeps distinct" in out
