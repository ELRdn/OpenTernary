"""G2 (accuracy with CI per arm) and G4 (anomaly counts per arm) from P4_RESULT.json. Run with venv-plot."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(r"E:\OpenTernary\runs\gemma4-ptq-landscape-001\p4-gen")
R = json.loads((ROOT / "P4_RESULT.json").read_text(encoding="utf-8"))
arms = [k for k in R if not k.startswith("_")]
NAME = {"A-best-ternary-size": "A-IQ1_M\n(A-best)", "supp-A-IQ2_XXS": "A-IQ2_XXS\n(supp.)"}
labels = [f"{NAME.get(a, a)}\n{R[a]['bytes'] / 1e9:.2f} GB" for a in arms]
x = np.arange(len(arms))
(ROOT / "figures").mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(13, 5))
for off, key, ci_key, name, c in (
    (-0.2, None, None, "greedy, normalized EM", "tab:blue"),
    (0.2, "sampled_mean_normalized", "sampled_mean_normalized_ci", "sampled x3, normalized EM", "tab:orange"),
):
    if key is None:
        v = np.array([R[a]["greedy"]["normalized"] for a in arms])
        lo = np.array([R[a]["greedy"]["normalized_ci"][0] for a in arms])
        hi = np.array([R[a]["greedy"]["normalized_ci"][1] for a in arms])
    else:
        v = np.array([R[a][key] for a in arms])
        lo = np.array([R[a][ci_key][0] for a in arms])
        hi = np.array([R[a][ci_key][1] for a in arms])
    ax.bar(x + off, 100 * v, 0.4, yerr=100 * np.vstack([v - lo, hi - v]), capsize=3, color=c, label=name)
ax.set_xticks(x, labels, fontsize=7)
ax.set_ylabel("accuracy % (64 closed-answer cases, 95% CI)")
ax.set_title("G2: SQuAD 32 + JSQuAD 32, exact match after normalization (llama-server, Vulkan)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "G2_task_accuracy.png", dpi=150)
plt.close(fig)

kinds = ["unterminated", "no_japanese", "repeated_unit", "empty", "symbols_only"]
fig, ax = plt.subplots(figsize=(13, 5))
bottom = np.zeros(len(arms))
for k in kinds:
    v = np.array(
        [
            sum(R[a][r]["anomalies"][k] for r in ("greedy", "sampled_seed1", "sampled_seed2", "sampled_seed3"))
            for a in arms
        ]
    )
    if v.any():
        ax.bar(x, v, 0.6, bottom=bottom, label=k)
        bottom += v
ax.set_xticks(x, labels, fontsize=7)
ax.set_ylabel("flagged responses (of 256 = 64 cases x 4 runs)")
ax.set_title("G4: anomalous responses (unterminated = no stop within 128 tokens)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "G4_anomalies.png", dpi=150)
plt.close(fig)
print("ok")
