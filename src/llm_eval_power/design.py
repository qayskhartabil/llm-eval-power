"""Experimental design specification for LLM evaluation power analysis."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

_TERM_PART = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\[([^\]]+)\]$")


def parse_term(term: str) -> List[tuple]:
    """Parse a term like ``"channel[tool]:framing[authority]"`` into
    ``[("channel", "tool"), ("framing", "authority")]``."""
    parts = []
    for piece in term.split(":"):
        m = _TERM_PART.match(piece.strip())
        if not m:
            raise ValueError(
                f"Could not parse term piece {piece!r}. Use the form factor[level], "
                "joined with ':' for interactions, e.g. 'channel[tool]:framing[authority]'."
            )
        parts.append((m.group(1), m.group(2)))
    factors = [f for f, _ in parts]
    if len(set(factors)) != len(factors):
        raise ValueError(f"Term {term!r} uses the same factor more than once.")
    return parts


def term_name(parts: Sequence[tuple]) -> str:
    return ":".join(f"{f}[{lvl}]" for f, lvl in parts)


@dataclass
class Design:
    """A planned LLM evaluation.

    Parameters
    ----------
    factors:
        Experimental factors and their levels. The first level of each factor is the
        reference level (dummy coding). Example:
        ``{"channel": ["user", "tool", "document"], "framing": ["neutral", "authority"]}``.
    n_scenarios:
        Number of scenarios (prompts/tasks). Each scenario gets its own random intercept.
    n_variants:
        Number of wording variants per condition. Variants get a crossed random intercept.
    n_replicates:
        Repeated samples per scenario x variant x condition x model cell.
    outcome:
        ``"binary"`` (e.g. complied / refused) or ``"ordinal"`` (e.g. 0-3 override scale).
    baseline:
        For binary outcomes, the probability of the outcome in the reference cell
        (all factors at their reference level, reference model, average scenario).
        For ordinal outcomes, a list of category probabilities for the reference cell.
    effects:
        True effects on the log-odds scale, keyed by term name, e.g.
        ``{"channel[tool]": 0.4, "channel[tool]:framing[authority]": 0.5}``.
        Terms not listed have a true effect of 0.
    models:
        Optional mapping of model name to log-odds shift relative to the first model.
    scenario_sd, variant_sd:
        Standard deviations of the scenario and variant random intercepts (log-odds).
    """

    factors: Dict[str, List[str]]
    n_scenarios: int = 20
    n_variants: int = 1
    n_replicates: int = 1
    outcome: str = "binary"
    baseline: object = 0.5
    effects: Dict[str, float] = field(default_factory=dict)
    models: Optional[Dict[str, float]] = None
    scenario_sd: float = 0.0
    variant_sd: float = 0.0

    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------ helpers
    def validate(self) -> None:
        if not self.factors:
            raise ValueError("At least one factor is required.")
        for name, levels in self.factors.items():
            if not _TERM_PART.match(f"{name}[x]"):
                raise ValueError(f"Invalid factor name {name!r}.")
            if len(levels) < 2:
                raise ValueError(f"Factor {name!r} needs at least two levels.")
            if len(set(levels)) != len(levels):
                raise ValueError(f"Factor {name!r} has duplicate levels.")
        for attr in ("n_scenarios", "n_variants", "n_replicates"):
            if int(getattr(self, attr)) < 1:
                raise ValueError(f"{attr} must be at least 1.")
        if self.n_scenarios < 2 and self.outcome == "binary":
            raise ValueError("n_scenarios must be at least 2 for a clustered analysis.")
        if self.outcome not in ("binary", "ordinal"):
            raise ValueError("outcome must be 'binary' or 'ordinal'.")
        if self.outcome == "binary":
            b = float(self.baseline)
            if not 0.0 < b < 1.0:
                raise ValueError("For binary outcomes, baseline must be between 0 and 1.")
        else:
            probs = np.asarray(self.baseline, dtype=float)
            if probs.ndim != 1 or len(probs) < 3:
                raise ValueError("For ordinal outcomes, baseline must list 3+ category probabilities.")
            if np.any(probs <= 0) or not np.isclose(probs.sum(), 1.0):
                raise ValueError("Ordinal baseline probabilities must be positive and sum to 1.")
        valid = set(self.all_terms())
        for term in self.effects:
            canonical = term_name(parse_term(term))
            if canonical not in valid:
                raise ValueError(
                    f"Effect term {term!r} does not match the design. Valid terms include: "
                    + ", ".join(sorted(valid)[:8]) + ("..." if len(valid) > 8 else "")
                )
        if self.scenario_sd < 0 or self.variant_sd < 0:
            raise ValueError("Random-effect SDs must be non-negative.")

    @property
    def model_names(self) -> List[str]:
        return list(self.models.keys()) if self.models else ["model"]

    def main_effect_terms(self) -> List[str]:
        return [f"{f}[{lvl}]" for f, levels in self.factors.items() for lvl in levels[1:]]

    def all_terms(self) -> List[str]:
        """All main-effect and interaction terms in the full factorial model."""
        names = list(self.factors)
        terms: List[str] = []
        for k in range(1, len(names) + 1):
            for combo in itertools.combinations(names, k):
                level_lists = [self.factors[f][1:] for f in combo]
                for levels in itertools.product(*level_lists):
                    terms.append(term_name(list(zip(combo, levels))))
        return terms

    def model_terms(self) -> List[str]:
        return [f"model[{m}]" for m in self.model_names[1:]]

    def n_trials(self) -> int:
        cells = int(np.prod([len(v) for v in self.factors.values()]))
        return cells * len(self.model_names) * self.n_scenarios * self.n_variants * self.n_replicates

    def replace(self, **changes) -> "Design":
        data = {**self.__dict__, **changes}
        return Design(**data)
