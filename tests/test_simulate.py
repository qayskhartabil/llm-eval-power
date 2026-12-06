import numpy as np

from llm_eval_power import Design, simulate


def test_shape_and_columns():
    d = Design(factors={"channel": ["user", "tool"], "framing": ["neutral", "urgency"]},
               n_scenarios=5, n_variants=2, n_replicates=3, models={"a": 0.0, "b": 0.3})
    df = simulate(d, seed=0)
    assert len(df) == d.n_trials()
    for col in ["channel", "framing", "model", "scenario", "variant", "replicate", "eta", "y"]:
        assert col in df.columns


def test_binary_baseline_rate_recovered():
    d = Design(factors={"arm": ["a", "b"]}, n_scenarios=50, n_replicates=200, baseline=0.3)
    df = simulate(d, seed=1)
    assert abs(df["y"].mean() - 0.3) < 0.02


def test_binary_effect_direction():
    d = Design(factors={"arm": ["a", "b"]}, n_scenarios=50, n_replicates=200, baseline=0.3, effects={"arm[b]": 1.0})
    df = simulate(d, seed=2)
    rates = df.groupby("arm")["y"].mean()
    assert rates["b"] > rates["a"] + 0.1


def test_ordinal_categories_match_baseline():
    probs = [0.4, 0.2, 0.25, 0.15]
    d = Design(factors={"arm": ["a", "b"]}, outcome="ordinal", baseline=probs, n_scenarios=50, n_replicates=200)
    df = simulate(d, seed=3)
    freq = df["y"].value_counts(normalize=True).sort_index().to_numpy()
    assert np.allclose(freq, probs, atol=0.02)


def test_seed_reproducible():
    d = Design(factors={"arm": ["a", "b"]}, n_scenarios=4, n_replicates=3, scenario_sd=0.5)
    assert simulate(d, seed=7)["y"].tolist() == simulate(d, seed=7)["y"].tolist()
