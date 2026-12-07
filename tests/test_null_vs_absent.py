"""A field that is gone and a field that holds null are different facts, and the output says which."""

import pytest

from guardrail.recheck import CannotRederive, Condition, evaluate
from scenarios.explain import condition_sentence, explain_entry
from tools.mailer_dependencies import canonical_email

STATUS = Condition("status", "==", "active")


def recheck_entry(verdict):
    return {"seq": 1, "run_id": "r", "event": "recheck", "payload": {"proposal": {}, "verdict": verdict}}


# ---- diffs ---------------------------------------------------------------------------

def test_deleted_and_null_fields_give_different_diffs():
    deleted = evaluate([STATUS], {})["diffs"]["status"]
    null = evaluate([STATUS], {"status": None})["diffs"]["status"]
    assert deleted == {"approved": "active", "current": None, "absent": True}
    assert null == {"approved": "active", "current": None}
    assert deleted != null


def test_both_still_block():
    for record in ({}, {"status": None}):
        assert evaluate([STATUS], record)["changed_fields"] == ["status"]


def test_missing_bound_field_is_marked_absent():
    assert evaluate([Condition("seats", "<=", 20)], {})["diffs"]["seats"]["absent"] is True


def test_viewer_uses_different_words_for_deleted_and_null():
    deleted = " ".join(explain_entry(recheck_entry(evaluate([STATUS], {}))))
    null = " ".join(explain_entry(recheck_entry(evaluate([STATUS], {"status": None}))))
    assert 'status is absent from the record (deleted or renamed); it was "active"' in deleted
    assert 'status changed from "active" to null' in null
    assert "absent" not in null


# ---- receipts --------------------------------------------------------------------------

def test_receipt_says_explicitly_when_no_canonicalisation_applied():
    assert STATUS.to_dict()["canonicalize"] == "identity"
    assert Condition("recipient_email", "==", "a@b.c", canonical_email).to_dict()["canonicalize"] == "canonical_email"


def test_identity_receipt_re_derives():
    assert evaluate([STATUS.to_dict()], {"status": "active"})["changed"] is False


def test_receipt_that_predates_the_field_cannot_be_re_derived():
    old = {"field": "status", "op": "==", "value": "active"}   # no canonicalize key at all
    with pytest.raises(CannotRederive, match="predates"):
        evaluate([old], {"status": "active"})


def test_viewer_distinguishes_no_canonicalisation_from_not_recorded():
    assert condition_sentence(STATUS.to_dict()) == 'status must stay "active"'
    assert condition_sentence({"field": "status", "op": "==", "value": "active"}).endswith(
        "(canonicalisation not recorded: older receipt)")
