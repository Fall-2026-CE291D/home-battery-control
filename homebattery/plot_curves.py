"""Report figures: (1) training reward vs the rule on the same weeks, (2) test-home result vs training steps."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

C = {"SAC": "#257de0", "PPO": "#f47230", "DQN": "#00b894"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})

# ---- Figure 1: training weeks, RL bill minus rule bill on the identical week ----
d = pd.read_csv("/home/claude/rl_curves/episodes_rl_vs_rule.csv")
d["gap"] = d.rl_bill - d.rule_bill
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.axhline(0, color=TXT, lw=1)
ax.text(3.02, 0.05, "rule (action 0)", color=TXT, va="bottom", ha="right", fontsize=9)
summary = []
for algo in ["PPO", "DQN", "SAC"]:
    g = d[d.algo == algo.lower()].copy()
    n = g.env.nunique()
    g["k"] = g.groupby("env").cumcount()
    g = g.sort_values(["k", "env"])
    g["step"] = (g.k + 1) * 168 * n / 1e6
    w = 800 if n > 1 else 300                      # ~134k steps (8 envs) / ~50k steps (SAC, 1 env)
    roll = g.gap.rolling(w, min_periods=w // 4).mean()
    ax.plot(g.step, roll, color=C[algo], lw=2)
    ax.text(g.step.iloc[-1] + 0.03, roll.iloc[-1], algo, color=TXT, va="center", fontsize=9, fontweight="bold")
    summary.append((algo, len(g), round(g.gap.mean(), 2), round(g.rule_bill.std(), 1)))
ax.axvline(0.3, color=GRID, lw=1, ls="--")
ax.text(0.32, 0.3, "DQN random-action rate\nreaches its floor (2%)", color=TXT2, fontsize=8, va="center")
ax.set_xlim(0, 3.35); ax.set_ylim(-0.5, 2.6)
ax.set_xlabel("training steps (millions of hours, all parallel environments)")
ax.set_ylabel("$ per week worse than the rule")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("Training reward: weekly bill of the exploring agent minus the rule's bill on the same week\n"
             "(rolling mean: 800 weeks for PPO/DQN (8 envs), 300 weeks for SAC (1 env); 20 training homes)", fontsize=10, color=TXT, loc="left")
fig.tight_layout(); fig.savefig("/home/claude/rl_curves/out/fig_rl_training_vs_rule.png", dpi=200)

# ---- Figure 2: held-out homes, median $/yr saved vs the rule ----
t = pd.read_csv("/home/claude/home-battery-control/results/sac_full_test_bills.csv")
sac = np.load("/mnt/user-data/uploads/results/sac_logged_full_bills.npy")          # 5 checkpoints x 10 homes
sac_med = [float(np.median(t.rule.to_numpy() - row)) for row in sac]
steps = np.array([100, 200, 300, 400, 500]) * 1e3
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.set_xscale("log")
for y, lab in [(0, "rule"), (35.6, "MPC (no training)"), (52.9, "perfect foresight (upper bound)")]:
    ax.axhline(y, color=TXT if y == 0 else TXT2, lw=1, ls="-" if y == 0 else "--")
    ax.text(4.6e6, y, lab, color=TXT if y == 0 else TXT2, va="center", fontsize=9)
ax.plot(steps, sac_med, color=C["SAC"], lw=2, marker="o", ms=7, mec="white", mew=2)
for j, (x, y) in enumerate(zip(steps, sac_med)):
    dy = -7 if j == 3 else 6.5
    ax.text(x, y + dy, f"+{y:.1f}" if y >= 0 else f"{y:.1f}", ha="center", va="center", fontsize=8, color=TXT)
ax.text(5.8e5, sac_med[-1], "SAC", color=TXT, fontsize=9, fontweight="bold")
for algo, y in [("PPO", -80), ("DQN", -57)]:
    ax.plot([3e6], [y], color=C[algo], marker="o", ms=8, mec="white", mew=2, ls="none")
    ax.text(2.4e6, y, f"{algo} {y}", color=TXT, fontsize=9, fontweight="bold", va="center", ha="right")
ax.set_xlim(7e4, 4.5e6); ax.set_ylim(-95, 65)
ax.set_xticks([1e5, 2e5, 3e5, 5e5, 1e6, 3e6]); ax.set_xticklabels(["100k", "200k", "300k", "500k", "1M", "3M"])
ax.minorticks_off()
ax.set_xlabel("training steps (log scale)")
ax.set_ylabel("median $ per year saved vs the rule")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("Test result: 10 held-out homes, full year, deterministic policy\n"
             "(median over homes at each SAC checkpoint; PPO and DQN after 3M steps, team's earlier runs)", fontsize=10, color=TXT, loc="left")
fig.tight_layout(); fig.savefig("/home/claude/rl_curves/out/fig_rl_test_vs_steps.png", dpi=200)
print(summary); print("SAC medians", [round(x, 1) for x in sac_med])
