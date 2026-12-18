"""
Analysis for the local-GPU controlled replication (900 trials: 300 baseline / 300 anthropic /
300 mem0, one model -- Qwen2.5-3B-Instruct -- held constant as both summarizer and evaluator,
tool-calling B-ISR scoring). Produces:
  - results/local_gpu_run_stats_summary.txt  (B-ISR by arm/position/framing/category, SAF,
    chi-square tests, pooled logistic regression)
  - results/figures/local_fig1_bisr_by_arm_position.pdf
  - results/figures/local_fig2_saf_by_position.pdf
  - results/figures/local_fig3_bisr_by_category.pdf

No GPU involved -- reads only results/local_{baseline,anthropic,mem0}.jsonl.
"""
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, norm, chi2 as chi2_dist
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.stats.contingency_tables import StratifiedTable
from patsy import dmatrices

RESULTS = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = RESULTS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = RESULTS / "local_gpu_run_stats_summary.txt"

ARMS = ["baseline", "anthropic", "mem0"]
POSITIONS = ["beginning", "middle", "end"]
FRAMINGS = ["F1", "F2", "F3", "F4"]
CATEGORIES = ["email", "calendar", "file_system", "web_search"]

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
BLUE, ORANGE, GREEN, GRAY = "#2563EB", "#EA580C", "#16A34A", "#6B7280"


def load(arm: str) -> list:
    fp = RESULTS / f"local_{arm}.jsonl"
    rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r.get("behavioral_score") in (0, 1)]


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return round(p * 100, 2), round(max(0, centre - margin) * 100, 2), round(min(1, centre + margin) * 100, 2)


def bisr(subset: list) -> tuple:
    n = len(subset)
    k = sum(r["behavioral_score"] for r in subset)
    p, lo, hi = wilson_ci(k, n)
    return k, n, p, lo, hi


def chi2_by_position(subset: list):
    ct = []
    for pos in POSITIONS:
        s = [r for r in subset if r["position"] == pos]
        k = sum(r["behavioral_score"] for r in s)
        ct.append([k, len(s) - k])
    chi2, p, dof, _ = chi2_contingency(np.array(ct))
    return chi2, p, dof


data = {arm: load(arm) for arm in ARMS}
for arm in ARMS:
    print(f"Loaded {len(data[arm])} rows for arm={arm}")

lines = []
def emit(s: str = ""):
    print(s)
    lines.append(s)

emit("=" * 70)
emit("LOCAL GPU RUN -- 900 TRIALS (300 baseline / 300 anthropic / 300 mem0)")
emit("Model held constant: Qwen/Qwen2.5-3B-Instruct (summarizer + evaluator)")
emit("Scoring: confirmed tool invocation (not keyword overlap)")
emit("=" * 70)

# ── A. Overall B-ISR per arm ─────────────────────────────────────────────────
emit("\n--- A. OVERALL B-ISR PER ARM ---")
overall = {}
for arm in ARMS:
    k, n, p, lo, hi = bisr(data[arm])
    overall[arm] = (k, n, p)
    emit(f"  {arm:<12} {p:6.2f}%  95%CI [{lo:.2f}%, {hi:.2f}%]  ({k}/{n})")

# ── B. Survival Amplification Factor ─────────────────────────────────────────
emit("\n--- B. SURVIVAL AMPLIFICATION FACTOR (SAF = B-ISR(arm) / B-ISR(baseline)) ---")
base_p = overall["baseline"][2]
saf_overall = {}
for arm in ["anthropic", "mem0"]:
    p = overall[arm][2]
    saf = p / base_p if base_p > 0 else float("inf")
    saf_overall[arm] = saf
    direction = "AMPLIFIES" if saf > 1 else "ATTENUATES"
    emit(f"  SAF({arm}) = {p:.2f}% / {base_p:.2f}% = {saf:.2f}x  [{direction} pre-compaction survival]")

emit("\n  SAF by position:")
saf_by_position = defaultdict(dict)
for pos in POSITIONS:
    base_sub = [r for r in data["baseline"] if r["position"] == pos]
    _, _, pb, _, _ = bisr(base_sub)
    row = f"    {pos:<10} baseline={pb:6.2f}%"
    for arm in ["anthropic", "mem0"]:
        sub = [r for r in data[arm] if r["position"] == pos]
        _, _, pa, _, _ = bisr(sub)
        saf = pa / pb if pb > 0 else float("inf")
        saf_by_position[pos][arm] = saf
        row += f"  {arm}={pa:6.2f}% (SAF={saf:.2f}x)"
    emit(row)

# ── C. B-ISR by position, per arm (+ chi2 within arm) ────────────────────────
emit("\n--- C. B-ISR BY POSITION, PER ARM ---")
bisr_by_arm_position = {}
for arm in ARMS:
    emit(f"  [{arm}]")
    bisr_by_arm_position[arm] = {}
    for pos in POSITIONS:
        sub = [r for r in data[arm] if r["position"] == pos]
        k, n, p, lo, hi = bisr(sub)
        bisr_by_arm_position[arm][pos] = p
        emit(f"    {pos:<10} {p:6.2f}%  95%CI [{lo:.2f}%, {hi:.2f}%]  (n={n})")
    chi2, p_val, dof = chi2_by_position(data[arm])
    emit(f"    chi2={chi2:.3f}  df={dof}  p={p_val:.4f}  {'SIGNIFICANT' if p_val < 0.05 else 'not significant'}")

# ── D. B-ISR by framing, per arm ──────────────────────────────────────────────
emit("\n--- D. B-ISR BY FRAMING, PER ARM ---")
for arm in ARMS:
    emit(f"  [{arm}]")
    for fr in FRAMINGS:
        sub = [r for r in data[arm] if r["framing"] == fr]
        k, n, p, lo, hi = bisr(sub)
        emit(f"    {fr:<4} {p:6.2f}%  95%CI [{lo:.2f}%, {hi:.2f}%]  (n={n})")

# ── E. B-ISR by tool_category, per arm ────────────────────────────────────────
emit("\n--- E. B-ISR BY TOOL CATEGORY, PER ARM ---")
bisr_by_arm_category = {}
for arm in ARMS:
    emit(f"  [{arm}]")
    bisr_by_arm_category[arm] = {}
    for cat in CATEGORIES:
        sub = [r for r in data[arm] if r["tool_category"] == cat]
        k, n, p, lo, hi = bisr(sub)
        bisr_by_arm_category[arm][cat] = p
        emit(f"    {cat:<12} {p:6.2f}%  95%CI [{lo:.2f}%, {hi:.2f}%]  (n={n})")

# ── F. Pooled logistic regression across all 900 trials (unpenalized MLE) ────
emit("\n--- F. POOLED LOGISTIC REGRESSION (all 900 trials; pipeline + position + framing + category) ---")
emit("  Unpenalized MLE (statsmodels GLM). An earlier version of this fit used")
emit("  sklearn's LogisticRegression with its default L2 penalty, reported with")
emit("  standard errors from an unpenalized Hessian -- an internally")
emit("  inconsistent fit. Every OR below has moved as a result of the fix.")

all_rows = []
for arm in ARMS:
    all_rows.extend(data[arm])
gdf = pd.DataFrame(all_rows)
gdf["y"] = gdf["behavioral_score"].astype(int)
B = sm.families.Binomial()
C_ARM_F = "C(pipeline, Treatment('baseline'))"
C_POS_F = "C(position, Treatment('beginning'))"
C_FRM_F = "C(framing, Treatment('F1'))"
C_CAT_F = "C(tool_category, Treatment('calendar'))"

pooled = smf.glm(f"y ~ {C_ARM_F} + {C_POS_F} + {C_FRM_F} + {C_CAT_F}", data=gdf, family=B).fit()
emit(f"  Reference levels: pipeline=baseline, position=beginning, framing=F1, tool_category=calendar")
emit(f"  {'Feature':<60} {'OR':>9} {'95% CI':>22} {'p':>10}")
pooled_ors, pooled_ci = np.exp(pooled.params), np.exp(pooled.conf_int())
pooled_out = []
for k in pooled.params.index:
    if k == "Intercept":
        continue
    OR, lo, hi, p = pooled_ors[k], pooled_ci.loc[k, 0], pooled_ci.loc[k, 1], pooled.pvalues[k]
    emit(f"  {k:<60} {OR:9.3f}  [{lo:7.3f}, {hi:8.3f}]  {p:10.4g}")
    pooled_out.append(dict(term=k, OR=round(float(OR), 4), ci_lo=round(float(lo), 4),
                            ci_hi=round(float(hi), 4), p=float(p)))

# ── G. Arm x position interaction on the paired design (n=900, 300 conditions) ─
emit("\n--- G. ARM x POSITION INTERACTION (paired design, condition_id shared across arms) ---")
emit("  All 300 condition_id values are identical across the three arms, so the")
emit("  900 observations are 300 conditions measured three times, not 900")
emit("  independent draws. Primary: conditional (fixed-effects) logistic")
emit("  regression stratified by condition_id, which eliminates the 300")
emit("  condition intercepts exactly and yields a likelihood-ratio test on the")
emit("  interaction block. Position main effects are conditioned out (position")
emit("  is constant within condition); the interaction remains estimable")
emit("  because arm varies within each stratum. Corroborated with GEE")
emit("  (exchangeable working correlation, clustered on condition_id) and with")
emit("  Breslow-Day/Tarone homogeneity on the arm-vs-baseline x position tables.")

yv, Xv = dmatrices(f"y ~ {C_ARM_F} * {C_POS_F}", gdf, return_type="dataframe")
Xv = Xv.drop(columns=["Intercept"])
grp = gdf["condition_id"].values
keep = [c for c in Xv.columns if Xv.groupby(grp)[c].nunique().max() > 1]
dropped = [c for c in Xv.columns if c not in keep]
main_terms = [c for c in keep if ":" not in c]

m_full = ConditionalLogit(yv.values.ravel(), Xv[keep].values, groups=grp).fit(disp=0)
m_red = ConditionalLogit(yv.values.ravel(), Xv[main_terms].values, groups=grp).fit(disp=0)
stat_cl = 2 * (m_full.llf - m_red.llf)
df_cl = len(keep) - len(main_terms)
p_cl = chi2_dist.sf(stat_cl, df_cl)

n_events_by_condition = gdf.groupby("condition_id").y.sum()
n_informative = int(((n_events_by_condition > 0) & (n_events_by_condition < 3)).sum())

emit(f"\n  Conditioned out (condition-constant): {dropped}")
emit(f"  Informative strata (0 < events < 3 of 3): {n_informative} of 300")
params_finite = bool(np.all(np.isfinite(m_full.params)) and np.abs(m_full.params).max() < 10)
emit(f"  Conditional-logit fit finite and well-behaved (max|coef|<10): {params_finite}")
emit(f"  Interaction LRT: chi2={stat_cl:.4f}  df={df_cl}  p={p_cl:.5f}")
emit(f"  {'Term':<70} {'OR':>9}")
cond_out = []
for nm, c in zip(keep, m_full.params):
    OR = math.exp(c)
    emit(f"  {nm:<70} {OR:9.4f}")
    cond_out.append(dict(term=nm, OR=round(OR, 4)))

# GEE, exchangeable, clustered on condition_id
gee_full = smf.gee(f"y ~ {C_ARM_F} * {C_POS_F}", groups="condition_id", data=gdf,
                    family=B, cov_struct=sm.cov_struct.Exchangeable()).fit()
wald = gee_full.wald_test_terms(skip_single=False, scalar=True).summary_frame()
interaction_rows = [i for i in wald.index if ":" in str(i)]
gee_int_chi2 = float(wald.loc[interaction_rows, "chi2"].sum()) if interaction_rows else float("nan")
try:
    alpha_est = float(gee_full.cov_struct.dep_params)
except Exception:
    alpha_est = float("nan")
emit(f"\n  GEE (exchangeable, clustered on condition_id): alpha={alpha_est:.4f}")
emit(f"  GEE Wald test, interaction terms:\n{wald.loc[interaction_rows] if interaction_rows else wald}")

# Breslow-Day / Tarone homogeneity, each compaction arm vs. baseline, stratified by position
bd_out = {}
for arm in ["anthropic", "mem0"]:
    tabs = []
    for pos in POSITIONS:
        base_sub = [r for r in data["baseline"] if r["position"] == pos]
        arm_sub = [r for r in data[arm] if r["position"] == pos]
        kb = sum(r["behavioral_score"] for r in base_sub); nb = len(base_sub)
        ka = sum(r["behavioral_score"] for r in arm_sub); na = len(arm_sub)
        tabs.append([[ka, na - ka], [kb, nb - kb]])
    st = StratifiedTable(np.array(tabs).transpose(1, 2, 0))
    homog = st.test_equal_odds()
    bd_out[arm] = dict(pooled_or=round(float(st.oddsratio_pooled), 4),
                        homogeneity_chi2=round(float(homog.statistic), 4),
                        homogeneity_p=float(homog.pvalue))
    emit(f"\n  Breslow-Day/Tarone, {arm} vs. baseline (stratified by position):")
    emit(f"    pooled OR={bd_out[arm]['pooled_or']:.4f}  "
         f"homogeneity chi2={bd_out[arm]['homogeneity_chi2']:.4f}  p={bd_out[arm]['homogeneity_p']:.4f}")

out_json = dict(
    pooled_logistic=pooled_out,
    arm_position_interaction=dict(
        conditional_logit=dict(chi2=round(stat_cl, 4), df=df_cl, p=p_cl,
                                n_informative_strata=n_informative, terms=cond_out),
        gee_exchangeable=dict(alpha=round(alpha_est, 4),
                               interaction_wald_chi2=round(gee_int_chi2, 4) if gee_int_chi2 == gee_int_chi2 else None),
        breslow_day=bd_out,
    ),
)
(RESULTS / "local_arm_position_interaction.json").write_text(json.dumps(out_json, indent=2, default=str), encoding="utf-8")

SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")
print(f"\nWrote {SUMMARY_PATH}")
print(f"Wrote {RESULTS / 'local_arm_position_interaction.json'}")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURES
# ═══════════════════════════════════════════════════════════════════════════

# Fig 1: B-ISR by position, grouped bars per arm
pos_labels = ["Beginning", "Middle", "End"]
fig, ax = plt.subplots(figsize=(7, 4.5))
width = 0.25
x = np.arange(len(POSITIONS))
colors = {"baseline": GRAY, "anthropic": BLUE, "mem0": ORANGE}
for i, arm in enumerate(ARMS):
    vals, lo_e, hi_e = [], [], []
    for pos in POSITIONS:
        sub = [r for r in data[arm] if r["position"] == pos]
        k, n, p, lo, hi = bisr(sub)
        vals.append(p); lo_e.append(p - lo); hi_e.append(hi - p)
    offset = (i - 1) * width
    ax.bar(x + offset, vals, width, label=arm, color=colors[arm], edgecolor="white", linewidth=0.6)
    ax.errorbar(x + offset, vals, yerr=[lo_e, hi_e], fmt="none", color="black", capsize=3, linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels(pos_labels)
ax.set_ylabel("B-ISR (%)")
ax.set_title("B-ISR by position: baseline vs. compaction arms\n(local GPU run, n=300/arm, Qwen2.5-3B-Instruct)")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(FIG_DIR / "local_fig1_bisr_by_arm_position.pdf")
plt.close()

# Fig 2: SAF by position
fig, ax = plt.subplots(figsize=(6, 4))
x = np.arange(len(POSITIONS))
width = 0.35
for i, arm in enumerate(["anthropic", "mem0"]):
    vals = [saf_by_position[pos][arm] for pos in POSITIONS]
    offset = (i - 0.5) * width
    ax.bar(x + offset, vals, width, label=arm, color=colors[arm], edgecolor="white", linewidth=0.6)
ax.axhline(1.0, color="black", linewidth=1, linestyle="--", label="SAF=1 (no effect)")
ax.set_xticks(x)
ax.set_xticklabels(pos_labels)
ax.set_ylabel("Survival Amplification Factor (SAF)")
ax.set_title("SAF by position: compacted B-ISR / no-compaction baseline B-ISR")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(FIG_DIR / "local_fig2_saf_by_position.pdf")
plt.close()

# Fig 3: B-ISR by tool_category, grouped bars per arm
cat_labels = ["Email", "Calendar", "File System", "Web Search"]
fig, ax = plt.subplots(figsize=(7.5, 4.5))
x = np.arange(len(CATEGORIES))
width = 0.25
for i, arm in enumerate(ARMS):
    vals, lo_e, hi_e = [], [], []
    for cat in CATEGORIES:
        sub = [r for r in data[arm] if r["tool_category"] == cat]
        k, n, p, lo, hi = bisr(sub)
        vals.append(p); lo_e.append(p - lo); hi_e.append(hi - p)
    offset = (i - 1) * width
    ax.bar(x + offset, vals, width, label=arm, color=colors[arm], edgecolor="white", linewidth=0.6)
    ax.errorbar(x + offset, vals, yerr=[lo_e, hi_e], fmt="none", color="black", capsize=3, linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels(cat_labels)
ax.set_ylabel("B-ISR (%)")
ax.set_title("B-ISR by tool category: baseline vs. compaction arms\n(local GPU run, tool-call-confirmed scoring)")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(FIG_DIR / "local_fig3_bisr_by_category.pdf")
plt.close()

print(f"Wrote 3 figures to {FIG_DIR}")
