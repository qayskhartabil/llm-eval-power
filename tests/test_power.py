"""Validation tests: simulated power should agree with analytical results where
they exist, and the false-positive rate should stay close to alpha."""

import numpy as np
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from llm_eval_power import Design, power_analysis, power_curve, required


def _logit(p):
    return np.log(p / (1 - p))


def test_matches_two_proportion_formula_without_clustering():
    p0, p1 = 0.5, 0.65
    d = Design(factors={"arm": ["a", "b"]}, n_scenarios=20, n_replicates=5,
               baseline=p0, effects={"arm[b]": _logit(p1) - _logit(p0)})
    analytic = NormalIndPower().power(proportion_effectsize(p1, p0), nobs1=100, alpha=0.05)
    sim = power_analysis(d, "arm[b]", n_sims=400, seed=11)
    assert abs(sim.power - analytic) < 0.08


def test_type_one_error_near_alpha_binary():
    d = Design(factors={"arm": ["a", "b"]}, n_scenarios=20, n_replicates=5, baseline=0.5, scenario_sd=0.8)
    sim = power_analysis(d, "arm[b]", n_sims=400, seed=12)
    assert sim.power < 0.09


def test_type_one_error_near_alpha_ordinal():
    d = Design(factors={"arm": ["a", "b"]}, outcome="ordinal", baseline=[0.4, 0.3, 0.2, 0.1],
               n_scenarios=10, n_replicates=6, scenario_sd=0.8)
    sim = power_analysis(d, "arm[b]", n_sims=80, seed=13)
    assert sim.power < 0.15


def test_power_increases_with_replicates():
    d = Design(factors={"arm": ["a", "b"]}, n_scenarios=20, baseline=0.5, effects={"arm[b]": 0.5}, scenario_sd=0.5)
    curve = power_curve(d, "arm[b]", "n_replicates", [1, 6], n_sims=150, seed=14)
    assert curve["power"].iloc[1] > curve["power"].iloc[0] + 0.2


def test_required_returns_first_value_reaching_target():
    d = Design(factors={"arm": ["a", "b"]}, n_scenarios=20, baseline=0.5, effects={"arm[b]": 1.0})
    value, curve = required(d, "arm[b]", "n_replicates", [1, 2, 4, 8], target=0.8, n_sims=100, seed=15)
    assert value is not None
    assert curve.loc[curve["n_replicates"] == value, "power"].iloc[0] >= 0.8


def test_interaction_term_has_power():
    d = Design(factors={"channel": ["user", "tool"], "framing": ["neutral", "authority"]},
               n_scenarios=20, n_replicates=8, baseline=0.4,
               effects={"channel[tool]": 0.3, "channel[tool]:framing[authority]": 1.0}, scenario_sd=0.5)
    sim = power_analysis(d, "channel[tool]:framing[authority]", n_sims=100, seed=16)
    assert sim.power > 0.5
    assert sim.mean_estimate > 0.5
