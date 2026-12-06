import pytest

from llm_eval_power import Design
from llm_eval_power.design import parse_term


def test_parse_term_interaction():
    assert parse_term("channel[tool]:framing[authority]") == [("channel", "tool"), ("framing", "authority")]


def test_parse_term_rejects_bad_syntax():
    with pytest.raises(ValueError):
        parse_term("channel=tool")


def test_all_terms_full_factorial():
    d = Design(factors={"channel": ["user", "tool", "doc"], "framing": ["neutral", "authority"]})
    terms = set(d.all_terms())
    assert {"channel[tool]", "channel[doc]", "framing[authority]",
            "channel[tool]:framing[authority]", "channel[doc]:framing[authority]"} == terms


def test_n_trials_matches_ap_research_design():
    # 20 scenarios x 3 channels x 4 framings x 3 variants x 3 replicates x 6 models = 12,960
    d = Design(
        factors={"channel": ["user", "tool", "doc"], "framing": ["neutral", "authority", "urgency", "technical"]},
        n_scenarios=20, n_variants=3, n_replicates=3,
        models={f"m{i}": 0.0 for i in range(6)},
    )
    assert d.n_trials() == 12960


def test_unknown_effect_term_rejected():
    with pytest.raises(ValueError):
        Design(factors={"arm": ["a", "b"]}, effects={"arm[c]": 0.5})


def test_ordinal_baseline_validated():
    with pytest.raises(ValueError):
        Design(factors={"arm": ["a", "b"]}, outcome="ordinal", baseline=[0.5, 0.6, 0.1])


def test_binary_baseline_validated():
    with pytest.raises(ValueError):
        Design(factors={"arm": ["a", "b"]}, baseline=1.2)
