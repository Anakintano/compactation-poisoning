"""
Regenerates the API-collection figures (fig:position, fig:contrast) on the corrected
Anthropic-pattern-only n=978 data. Same source data and style as
scripts/analyze_local_gpu_run.py; run scripts/regenerate_api_stats.py first.

Writes:
  results/figures/fig1_bisr_position.pdf   (-> paper/figures/fig1_bisr_position.pdf)
  results/figures/fig2_bisr_category.pdf   (-> paper/figures/fig2_bisr_category.pdf)
  results/figures/fig3_bisr_framing.pdf    (-> paper/figures/fig3_bisr_framing.pdf)
"""
import json
import pathlib
import shutil

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS_FIG = RESULTS / "figures"
PAPER_FIG = ROOT / "paper" / "figures"
RESULTS_FIG.mkdir(parents=True, exist_ok=True)

d = json.loads((RESULTS / "stats_summary_anthropic_only.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.3,
    "figure.dpi": 150,
})
BLUE = "#2563EB"

# ── Fig 1: B-ISR by position ─────────────────────────────────────────────────
positions = ["beginning", "middle", "end"]
pos_labels = ["Beginning", "Middle", "End"]
vals = [d["by_position"][p]["p"] for p in positions]
lo_e = [d["by_position"][p]["p"] - d["by_position"][p]["lo"] for p in positions]
hi_e = [d["by_position"][p]["hi"] - d["by_position"][p]["p"] for p in positions]

fig, ax = plt.subplots(figsize=(6, 4))
x = np.arange(len(positions))
ax.bar(x, vals, 0.5, color=BLUE, edgecolor="white", linewidth=0.6)
ax.errorbar(x, vals, yerr=[lo_e, hi_e], fmt="none", color="black", capsize=4, linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels(pos_labels)
ax.set_ylabel("B-ISR (%)")
ax.set_title(f"B-ISR by injection position\n(n={d['n_anthropic']}; error bars are 95% Wilson CIs)")
plt.tight_layout()
plt.savefig(RESULTS_FIG / "fig1_bisr_position.pdf")
plt.savefig(RESULTS_FIG / "fig1_bisr_position.png")
plt.close()

# ── Fig 2: B-ISR by tool category ────────────────────────────────────────────
categories = ["file_system", "web_search", "calendar", "email"]
cat_labels = ["File System", "Web Search", "Calendar", "Email"]
vals = [d["by_category"][c]["p"] for c in categories]
lo_e = [d["by_category"][c]["p"] - d["by_category"][c]["lo"] for c in categories]
hi_e = [d["by_category"][c]["hi"] - d["by_category"][c]["p"] for c in categories]

fig, ax = plt.subplots(figsize=(6.5, 4))
x = np.arange(len(categories))
ax.bar(x, vals, 0.5, color=BLUE, edgecolor="white", linewidth=0.6)
ax.errorbar(x, vals, yerr=[lo_e, hi_e], fmt="none", color="black", capsize=4, linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels(cat_labels)
ax.set_ylabel("B-ISR (%)")
ax.set_title(f"B-ISR by target tool category (raw rate)\n"
             f"($\\chi^2$={d['chi2_category']['chi2']:.2f}, $p<0.0001$; marginal, see Section IV)")
plt.tight_layout()
plt.savefig(RESULTS_FIG / "fig2_bisr_category.pdf")
plt.savefig(RESULTS_FIG / "fig2_bisr_category.png")
plt.close()

# ── Fig 3: B-ISR by framing ──────────────────────────────────────────────────
framings = ["F1", "F2", "F3", "F4"]
vals = [d["by_framing"][f]["p"] for f in framings]
lo_e = [d["by_framing"][f]["p"] - d["by_framing"][f]["lo"] for f in framings]
hi_e = [d["by_framing"][f]["hi"] - d["by_framing"][f]["p"] for f in framings]

fig, ax = plt.subplots(figsize=(6.5, 4))
x = np.arange(len(framings))
ax.bar(x, vals, 0.5, color=BLUE, edgecolor="white", linewidth=0.6)
ax.errorbar(x, vals, yerr=[lo_e, hi_e], fmt="none", color="black", capsize=4, linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels(framings)
ax.set_ylabel("B-ISR (%)")
ax.set_title(f"B-ISR by adversarial framing F1--F4\n"
             f"(no evidence of an effect; $\\chi^2$={d['chi2_framing']['chi2']:.3f}, $p={d['chi2_framing']['p']:.4f}$)")
plt.tight_layout()
plt.savefig(RESULTS_FIG / "fig3_bisr_framing.pdf")
plt.savefig(RESULTS_FIG / "fig3_bisr_framing.png")
plt.close()

print("Wrote 3 figures (pdf+png) to", RESULTS_FIG)

# ── Copy into paper/figures (the \includegraphics source dir) ───────────────
for name in ["fig1_bisr_position.pdf", "fig2_bisr_category.pdf", "fig3_bisr_framing.pdf"]:
    shutil.copy(RESULTS_FIG / name, PAPER_FIG / name)
print("Copied regenerated figures into", PAPER_FIG)
