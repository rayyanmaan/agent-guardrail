"""naive_policy still runs every Bound's limit, so validation inside a limit is never skipped."""

import pytest

from guardrail.policy import POLICIES, Bound, Equality, naive_policy
from guardrail.recheck import Condition

DECISION = {"plan": "starter", "status": "active", "seats": 5}


def validating_limit(proposal):
    if proposal["new_value"] not in ("growth", "enterprise"):
        raise ValueError(f"no seat cap for plan {proposal['new_value']!r}")
    return 20


DEPS = (Equality("plan"), Equality("status"), Bound("seats", "<=", validating_limit))


@pytest.mark.parametrize("policy", ["naive", "bounded", "canonical"])
def test_a_validating_limit_raises_under_every_policy(policy):
    with pytest.raises(ValueError, match="no seat cap"):
        POLICIES[policy](DEPS, {"new_value": "platinum"}, DECISION)


def test_naive_calls_each_limit_once():
    calls = []

    def counting_limit(proposal):
        calls.append(proposal)
        return 20

    naive_policy((Equality("plan"), Bound("seats", "<=", counting_limit)), {"new_value": "growth"}, DECISION)
    assert len(calls) == 1


def test_naive_conditions_are_unchanged_by_the_guard():
    conditions = naive_policy(DEPS, {"new_value": "growth"}, DECISION)
    assert conditions == [Condition("plan", "==", "starter"), Condition("status", "==", "active"),
                          Condition("seats", "==", 5)]
