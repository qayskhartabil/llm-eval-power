# llm-eval-power

> **How many trials does an LLM evaluation actually need?** A simulation-based power analysis tool for AI experiments.

Many LLM evaluations compare models, prompts, or conditions and report differences without checking whether they ran enough trials to trust them. Standard power formulas don't fit these experiments well, because trials are **clustered** (the same scenarios and wording variants appear in every condition) and outcomes are often **binary or ordinal**. `llm-eval-power` estimates power by simulation: it generates many datasets from your planned design, runs the planned analysis on each one, and reports how often the effect you care about is detected.

## Install

```bash
pip install -e .            # from a clone of this repo
pip install -e ".[dev]"     # with test dependencies
```

## Quick start

```python
from llm_eval_power import Design, power_analysis, power_curve

design = Design(
    factors={"channel": ["user", "tool", "document"],
             "framing": ["neutral", "authority", "urgency", "technical"]},
    n_scenarios=20, n_variants=3,
    baseline=0.30,                                   # P(outcome) in the reference cell
    effects={"channel[tool]": 0.3,                   # true effects, log-odds scale
             "framing[authority]": 0.4,
             "channel[tool]:framing[authority]": 0.6},
    models={"model_a": 0.0, "model_b": -0.4, "model_c": 0.5},
    scenario_sd=1.0, variant_sd=0.3,                 # random-intercept SDs
)

print(power_analysis(design, "channel[tool]:framing[authority]", n_sims=200, seed=1))

curve = power_curve(design, "channel[tool]:framing[authority]",
                    "n_replicates", [1, 2, 3, 5], n_sims=200, seed=1)
```

Terms use the form `factor[level]`, joined with `:` for interactions. The first level of each factor is the reference.

### Command line

```bash
llm-eval-power examples/design.json --test "channel[tool]:framing[authority]" --sims 500
llm-eval-power examples/design.json --test "channel[tool]" --curve n_replicates 1,2,3,5
```

## Example result

From [`examples/agent_compliance_example.py`](examples/agent_compliance_example.py): a 3 × 4 channel-by-framing design with 3 models, 20 scenarios, and 3 wording variants, testing an interaction of 0.6 log-odds (illustrative effect sizes).

| Replicates per cell | Total trials | Power | 95% MC interval |
|---|---|---|---|
| 1 | 2,160 | 0.36 | 0.27 – 0.44 |
| 2 | 4,320 | 0.73 | 0.65 – 0.81 |
| 3 | 6,480 | 0.81 | 0.74 – 0.88 |
| 5 | 10,800 | 0.98 | 0.95 – 1.00 |

![Power curve](examples/power_curve.svg)

With these assumptions, about 3 replicates per cell are needed to reach 80% power. One replicate per cell, a common default, would miss a real interaction almost two thirds of the time.

## How it works

1. **Simulate.** Each trial's log-odds is the reference-cell baseline plus the effects of its condition and model, plus a random intercept for its scenario and its wording variant. Binary outcomes are drawn from a Bernoulli distribution. Ordinal outcomes are drawn from a cumulative-logit (proportional odds) model whose reference-cell category probabilities you specify.
2. **Analyze.**
   - **Binary:** logistic GEE with an exchangeable working correlation, clustered by scenario, using the Mancl–DeRouen bias-reduced sandwich covariance. The plain robust covariance is anti-conservative with around 20 clusters.
   - **Ordinal:** proportional-odds (ordered logit) regression with scenario fixed effects.
3. **Count.** Power is the share of simulations with *p* < α for the tested term, reported with a Monte Carlo standard error.

## Validation

The test suite (`pytest`) checks the tool against known answers:

- **Analytical agreement.** With no clustering, simulated power for a two-group comparison matches the closed-form two-proportion power formula (within Monte Carlo error).
- **False-positive rate.** With a true effect of zero and strong scenario clustering, the rejection rate stays close to α for both binary and ordinal analyses.
- **Sanity checks.** Simulated baseline rates and ordinal category frequencies match their inputs. Power increases with replicates. Seeds are reproducible. The trial count for a 20 × 3 × 4 × 3 × 3 × 6 design equals 12,960.

## Limitations

- **Effects are specified on the conditional (scenario-specific) log-odds scale.** GEE estimates population-averaged effects, which are smaller in magnitude when `scenario_sd` is large. This affects `mean_estimate`, but the test of whether an effect is zero remains valid.
- **The ordinal analysis does not model variant-level variation.** With a large `variant_sd`, ordinal power estimates are somewhat optimistic.
- **Simulation is only as good as its assumptions.** Use pilot data to choose realistic `baseline`, `scenario_sd`, and effect sizes, and report the values you assumed.

## Roadmap

- [x] Binary and ordinal outcomes with scenario and variant random effects
- [x] Power curves and a "required sample size" search
- [x] Command-line interface
- [x] Validation against analytical formulas
- [ ] Case study: re-examine sample sizes in published LLM evaluations
- [ ] Optional mixed-model (GLMM) analysis for comparison with GEE

## License

MIT
