"""Simulate evaluation data from a Design."""

from __future__ import annotations

import itertools
from typing import Optional

import numpy as np
import pandas as pd

from .design import Design, parse_term, term_name


def _logit(p):
    p = np.asarray(p, dtype=float)
    return np.log(p / (1.0 - p))


def design_columns(df: pd.DataFrame, design: Design) -> pd.DataFrame:
    """Dummy-coded columns for every factorial term and model, named like
    ``channel[tool]`` and ``channel[tool]:framing[authority]``."""
    cols = {}
    for term in design.all_terms():
        col = np.ones(len(df))
        for factor, level in parse_term(term):
            col = col * (df[factor].to_numpy() == level)
        cols[term] = col
    for m in design.model_names[1:]:
        cols[f"model[{m}]"] = (df["model"].to_numpy() == m).astype(float)
    return pd.DataFrame(cols, index=df.index)


def simulate(design: Design, rng: Optional[np.random.Generator] = None, seed: Optional[int] = None) -> pd.DataFrame:
    """Draw one simulated dataset.

    Returns a DataFrame with one row per trial and columns for each factor,
    ``model``, ``scenario``, ``variant``, ``replicate``, the true linear predictor
    ``eta`` and the outcome ``y``.
    """
    if rng is None:
        rng = np.random.default_rng(seed)

    factor_names = list(design.factors)
    rows = list(
        itertools.product(
            *[design.factors[f] for f in factor_names],
            design.model_names,
            range(design.n_scenarios),
            range(design.n_variants),
            range(design.n_replicates),
        )
    )
    df = pd.DataFrame(rows, columns=factor_names + ["model", "scenario", "variant", "replicate"])

    X = design_columns(df, design)
    eta = np.zeros(len(df))
    for term, beta in design.effects.items():
        eta += beta * X[term_name(parse_term(term))].to_numpy()
    if design.models:
        for m, shift in design.models.items():
            eta += shift * (df["model"].to_numpy() == m)

    scen_re = rng.normal(0.0, design.scenario_sd, design.n_scenarios) if design.scenario_sd > 0 else np.zeros(design.n_scenarios)
    var_re = rng.normal(0.0, design.variant_sd, design.n_variants) if design.variant_sd > 0 else np.zeros(design.n_variants)
    eta += scen_re[df["scenario"].to_numpy()] + var_re[df["variant"].to_numpy()]

    if design.outcome == "binary":
        p = 1.0 / (1.0 + np.exp(-(_logit(design.baseline) + eta)))
        y = rng.binomial(1, p)
    else:
        probs = np.asarray(design.baseline, dtype=float)
        # P(Y <= k) = logistic(tau_k - eta) for k = 0..K-2
        taus = _logit(np.cumsum(probs)[:-1])
        latent = eta + rng.logistic(0.0, 1.0, len(df))
        y = (latent[:, None] > taus[None, :]).sum(axis=1)

    df["eta"] = eta
    df["y"] = y.astype(int)
    return df
