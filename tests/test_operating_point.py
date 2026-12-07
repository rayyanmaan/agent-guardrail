"""The case mix each rate is measured on, printed with the rates as part of the operating point."""

from scenarios.benchmark import SCENARIOS
from scenarios.metrics import case_mix


def test_headline_case_mix():
    assert case_mix(SCENARIOS) == "N=27: 11 in-scope dangerous, 1 out-of-scope dangerous, 15 legitimate"


def test_validation_pass_case_mix_drops_the_scripted_only_case():
    validation = [s for s in SCENARIOS if not s.scripted_only]
    assert case_mix(validation) == "N=26: 11 in-scope dangerous, 0 out-of-scope dangerous, 15 legitimate"
