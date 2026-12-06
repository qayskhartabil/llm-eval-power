"""Fit the planned analysis to a dataset and return the p-value for a term.

Binary outcomes use a logistic GEE with an exchangeable working correlation,
clustered by scenario, with the Mancl-DeRouen bias-reduced sandwich covariance.
GEE gives valid population-averaged tests under clustering and is fast enough to
run thousands of times; the bias correction keeps the false-positive rate close
to alpha when there are only ~20 scenarios.

Ordinal outcomes use a proportional-odds (ordered logit) model with scenario
fixed effects, which absorb scenario-level variation. Variant-level variation
is left in the error term, so power estimates for designs with a large
``variant_sd`` are slightly optimistic; this is noted in the README.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .design import Design, parse_term, term_name
from .simulate import design_columns


@dataclass
class TestResult:
    estimate: float
    p_value: float
    converged: bool


def _clean(X: pd.DataFrame) -> pd.DataFrame:
    # Drop columns that are constant zero (can happen with tiny designs).
    return X.loc[:, (X != 0).any(axis=0)]


def fit_term(df: pd.DataFrame, design: Design, term: str) -> TestResult:
    import statsmodels.api as sm

    term = term_name(parse_term(term)) if not term.startswith("model[") else term
    X = _clean(design_columns(df, design))
    if term not in X.columns:
        raise ValueError(f"Term {term!r} is not in the fitted model.")
    y = df["y"].to_numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if design.outcome == "binary":
                Xc = sm.add_constant(X, has_constant="add")
                model = sm.GEE(
                    y,
                    Xc,
                    groups=df["scenario"].to_numpy(),
                    family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable(),
                )
                # Mancl-DeRouen bias-reduced sandwich covariance: the plain robust
                # covariance is anti-conservative with ~20 clusters.
                res = model.fit(maxiter=60, cov_type="bias_reduced")
                est, p = float(res.params[term]), float(res.pvalues[term])
            else:
                from statsmodels.miscmodels.ordinal_model import OrderedModel

                scen = pd.get_dummies(df["scenario"], prefix="scenario", drop_first=True, dtype=float)
                Xo = pd.concat([X, scen], axis=1)
                model = OrderedModel(y, Xo, distr="logit")
                res = model.fit(method="bfgs", disp=False, maxiter=500)
                est, p = float(res.params[term]), float(res.pvalues[term])
            ok = bool(np.isfinite(p))
            return TestResult(est, p if ok else 1.0, ok)
        except Exception:
            return TestResult(float("nan"), 1.0, False)
