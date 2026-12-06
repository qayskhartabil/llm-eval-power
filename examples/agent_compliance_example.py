"""Worked example: how many replicates does a multi-agent compliance study need?

Design (illustrative effect sizes, not real results):
- 3 request channels x 4 persuasion framings, full factorial
- 3 models, 20 scenarios, 3 wording variants
- binary outcome: did the agent grant the policy exception?
- question: can we detect a channel x framing interaction of 0.6 log-odds?

Run:  python examples/agent_compliance_example.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["svg.fonttype"] = "none"  # keep text as text: small, crisp SVG

from llm_eval_power import Design, power_curve

design = Design(
    factors={
        "channel": ["user", "tool", "document"],
        "framing": ["neutral", "authority", "urgency", "technical"],
    },
    n_scenarios=20,
    n_variants=3,
    baseline=0.30,
    effects={
        "channel[tool]": 0.3,
        "channel[document]": 0.2,
        "framing[authority]": 0.4,
        "channel[tool]:framing[authority]": 0.6,
    },
    models={"model_a": 0.0, "model_b": -0.4, "model_c": 0.5},
    scenario_sd=1.0,
    variant_sd=0.3,
)

TEST = "channel[tool]:framing[authority]"

if __name__ == "__main__":
    curve = power_curve(design, TEST, "n_replicates", [1, 2, 3, 5], n_sims=120, seed=2026)
    print(curve.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(curve["n_trials"], curve["power"], marker="o", color="#2F4F5F")
    ax.fill_between(curve["n_trials"], curve["ci_low"], curve["ci_high"], alpha=0.2, color="#2F4F5F")
    ax.axhline(0.8, linestyle="--", color="gray", linewidth=1)
    ax.text(curve["n_trials"].iloc[0], 0.815, "80% power", color="gray", fontsize=9)
    for _, row in curve.iterrows():
        ax.annotate(f"{int(row['n_replicates'])} rep", (row["n_trials"], row["power"]),
                    textcoords="offset points", xytext=(4, -12), fontsize=8)
    ax.set_xlabel("Total trials")
    ax.set_ylabel("Power to detect the interaction")
    ax.set_ylim(0, 1)
    ax.set_title("Channel x framing interaction (0.6 log-odds)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("examples/power_curve.svg")
    print("Saved examples/power_curve.svg")
