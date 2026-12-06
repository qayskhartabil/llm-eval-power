"""llm-eval-power: simulation-based power analysis for LLM evaluation experiments."""

from .design import Design
from .simulate import simulate
from .analyze import fit_term
from .power import PowerResult, power_analysis, power_curve, required

__all__ = ["Design", "simulate", "fit_term", "PowerResult", "power_analysis", "power_curve", "required"]
__version__ = "0.1.0"
