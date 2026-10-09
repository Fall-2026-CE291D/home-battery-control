"""Battery controllers. Interface: controller(t, soc, data) -> requested battery power u (kW; + charge, - discharge).

To add: MPC (Steps 1-2), perfect-foresight LP (upper bound), RL policy (Step 3). Formulation: README.md.
"""


def rule_based(t, soc, data):
    """Baseline: charge with surplus solar, otherwise discharge to cover the shortfall."""
    return data["S"].iat[t] - data["L"].iat[t]
