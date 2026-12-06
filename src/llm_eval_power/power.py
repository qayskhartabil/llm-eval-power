"""Monte Carlo power estimation."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .analyze import fit_term
from .design import Design
from .simulate import simulate


@dataclass
class PowerResult:
    term: str
    power: float
    mc_se: float
    n_sims: int
    n_failed: int
    n_trials: int
    alpha: float
    mean_estimate: float

    def ci(self, z: float = 1.96):
        return (max(0.0, self.power - z * self.mc_se), min(1.0, self.power + z * self.mc_se))

    def __str__(self) -> str:
        lo, hi = self.ci()
        return (
            f"Power for {self.term}: {self.power:.3f} (95% MC CI {lo:.3f}-{hi:.3f}) "
            f"from {self.n_sims} simulations of {self.n_trials:,} trials each "
            f"(alpha={self.alpha}, failed fits={self.n_failed})"
        )

    def to_dict(self) -> dict:
        return asdict(self)


def power_analysis(
    design: Design,
    test: str,
    n_sims: int = 200,
    alpha: float = 0.05,
    seed: Optional[int] = None,
    two_sided_direction: bool = False,
) -> PowerResult:
    """Estimate the power to detect ``test`` at level ``alpha``.

    If ``two_sided_direction`` is True, a simulation only counts as a success when
    the estimate also has the same sign as the true effect.
    """
    rng = np.random.default_rng(seed)
    true_effect = design.effects.get(test, 0.0)
    hits, failed, estimates = 0, 0, []
    for _ in range(n_sims):
        df = simulate(design, rng=rng)
        r = fit_term(df, design, test)
        if not r.converged:
            failed += 1
            continue
        estimates.append(r.estimate)
        significant = r.p_value < alpha
        if significant and two_sided_direction and true_effect != 0:
            significant = np.sign(r.estimate) == np.sign(true_effect)
        hits += int(significant)
    power = hits / n_sims
    return PowerResult(
        term=test,
        power=power,
        mc_se=float(np.sqrt(power * (1 - power) / n_sims)),
        n_sims=n_sims,
        n_failed=failed,
        n_trials=design.n_trials(),
        alpha=alpha,
        mean_estimate=float(np.mean(estimates)) if estimates else float("nan"),
    )


def power_curve(
    design: Design,
    test: str,
    param: str,
    values: Iterable,
    n_sims: int = 200,
    alpha: float = 0.05,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Power across values of one design parameter (e.g. ``n_replicates``)."""
    rows = []
    for i, v in enumerate(values):
        d = design.replace(**{param: v})
        r = power_analysis(d, test, n_sims=n_sims, alpha=alpha, seed=None if seed is None else seed + i)
        lo, hi = r.ci()
        rows.append({param: v, "n_trials": r.n_trials, "power": r.power, "ci_low": lo, "ci_high": hi, "failed_fits": r.n_failed})
    return pd.DataFrame(rows)


def required(
    design: Design,
    test: str,
    param: str,
    values: Iterable,
    target: float = 0.8,
    n_sims: int = 200,
    alpha: float = 0.05,
    seed: Optional[int] = None,
):
    """Smallest value of ``param`` (from ``values``, in order) that reaches ``target`` power.
    Returns ``(value, curve)``; value is None if no tested value reaches the target."""
    curve = power_curve(design, test, param, values, n_sims=n_sims, alpha=alpha, seed=seed)
    hit = curve[curve["power"] >= target]
    return (hit.iloc[0][param] if len(hit) else None), curve
