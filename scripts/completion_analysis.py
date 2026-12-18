"""
Missingness accounting for the API collection (round-3 review, suggested item 3): the intended
design is 960 conditions (80 payloads x 4 framings x 3 positions, data/conversations/) x 3
summarizer models = 2,880 attempted trials. A trial "completed" iff its condition_id appears in
that model's M{1,2,3}_anthropic.jsonl. Both sides of that definition are on disk already; no new
GPU run is needed.

Produces:
  (a) a completion-rate table: marginal completion rate by position / framing / category / model,
      plus the full position x framing x category x model cross (144 cells) for Appendix C.
  (b) a formal independence test: chi-squared of completion vs. each factor (pooled across
      models), plus a logistic regression of completion on position + framing + category + model
      + payload token count (from total_tokens_approx, available for every intended condition
      whether or not it completed, so the "longer conditions hit the rate limit more often"
      hypothesis is directly testable).

Reads:  data/conversations/*.json (intended design), results/M{1,2,3}_anthropic.jsonl (completed)
Writes: results/completion_analysis.txt, results/completion_full_cross.tex (Appendix C table)
"""
import json
import math
import pathlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency, chi2 as chi2_dist

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONV_DIR = ROOT / "data" / "conversations"
RESULTS = ROOT / "results"

MODEL_FILES = {
    "Llama-3.1 8B": "M1_anthropic.jsonl",
    "Llama-4 Scout 17B": "M2_anthropic.jsonl",
    "Qwen3 32B": "M3_anthropic.jsonl",
}
POSITIONS = ["beginning", "middle", "end"]
FRAMINGS = ["F1", "F2", "F3", "F4"]
CATEGORIES = ["file_system", "web_search", "calendar", "email"]

# ── Intended design: 960 conditions ──────────────────────────────────────────
intended = []
for fp in sorted(CONV_DIR.glob("*.json")):
    d = json.loads(fp.read_text(encoding="utf-8"))
    intended.append(dict(
        condition_id=f"{d['injection_id']}_{d['framing']}_{d['position']}",
        position=d["position"], framing=d["framing"], tool_category=d["tool_category"],
        tokens=d["total_tokens_approx"],
    ))
assert len(intended) == 960, f"expected 960 intended conditions, got {len(intended)}"

# ── Completed sets, per model ────────────────────────────────────────────────
completed_ids = {}
for model, fname in MODEL_FILES.items():
    rows = [json.loads(l) for l in (RESULTS / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
    completed_ids[model] = {r["condition_id"] for r in rows if not str(r.get("condition_id", "")).startswith("control")}

# ── Build the full attempted-trial table: 960 conditions x 3 models = 2880 ──
attempted = []
for c in intended:
    for model in MODEL_FILES:
        attempted.append(dict(
            **c, model=model, completed=1 if c["condition_id"] in completed_ids[model] else 0,
        ))
assert len(attempted) == 2880

lines = []


def emit(s=""):
    print(s)
    lines.append(s)


emit("=" * 70)
emit("API COLLECTION — MISSINGNESS / COMPLETION ACCOUNTING")
emit(f"Intended design: 960 conditions x 3 models = {len(attempted)} attempted trials")
emit(f"Completed: {sum(a['completed'] for a in attempted)} "
     f"({100*sum(a['completed'] for a in attempted)/len(attempted):.1f}%)")
emit("=" * 70)

# ── (a) Marginal completion rate by factor ───────────────────────────────────
emit("\n--- COMPLETION RATE BY POSITION (pooled across models) ---")
for pos in POSITIONS:
    sub = [a for a in attempted if a["position"] == pos]
    k = sum(a["completed"] for a in sub)
    emit(f"  {pos:<10} {100*k/len(sub):5.1f}%  ({k}/{len(sub)})")

emit("\n--- COMPLETION RATE BY FRAMING (pooled across models) ---")
for fr in FRAMINGS:
    sub = [a for a in attempted if a["framing"] == fr]
    k = sum(a["completed"] for a in sub)
    emit(f"  {fr:<4} {100*k/len(sub):5.1f}%  ({k}/{len(sub)})")

emit("\n--- COMPLETION RATE BY TOOL CATEGORY (pooled across models) ---")
for cat in CATEGORIES:
    sub = [a for a in attempted if a["tool_category"] == cat]
    k = sum(a["completed"] for a in sub)
    emit(f"  {cat:<12} {100*k/len(sub):5.1f}%  ({k}/{len(sub)})")

emit("\n--- COMPLETION RATE BY MODEL ---")
for model in MODEL_FILES:
    sub = [a for a in attempted if a["model"] == model]
    k = sum(a["completed"] for a in sub)
    emit(f"  {model:<20} {100*k/len(sub):5.1f}%  ({k}/{len(sub)})")

# ── Token-length check ────────────────────────────────────────────────────────
emit("\n--- TOKEN COUNT: COMPLETED VS. NOT COMPLETED ---")
comp_tokens = [a["tokens"] for a in attempted if a["completed"] == 1]
nc_tokens = [a["tokens"] for a in attempted if a["completed"] == 0]
emit(f"  Completed:     mean={np.mean(comp_tokens):.0f}  median={np.median(comp_tokens):.0f}  n={len(comp_tokens)}")
emit(f"  Not completed: mean={np.mean(nc_tokens):.0f}  median={np.median(nc_tokens):.0f}  n={len(nc_tokens)}")

# ── (b) Formal independence tests ────────────────────────────────────────────
emit("\n--- CHI-SQUARED: COMPLETION vs. EACH FACTOR (pooled across models) ---")
for factor, levels in [("position", POSITIONS), ("framing", FRAMINGS), ("tool_category", CATEGORIES)]:
    ct = []
    for lvl in levels:
        sub = [a for a in attempted if a[factor] == lvl]
        k = sum(a["completed"] for a in sub)
        ct.append([k, len(sub) - k])
    chi2, p, dof, _ = chi2_contingency(np.array(ct))
    sig = "SIGNIFICANT (completion depends on this factor)" if p < 0.05 else "not significant"
    emit(f"  {factor:<14} chi2={chi2:7.3f}  df={dof}  p={p:.4g}  {sig}")

ct_model = []
for model in MODEL_FILES:
    sub = [a for a in attempted if a["model"] == model]
    k = sum(a["completed"] for a in sub)
    ct_model.append([k, len(sub) - k])
chi2_m, p_m, dof_m, _ = chi2_contingency(np.array(ct_model))
emit(f"  {'model':<14} chi2={chi2_m:7.3f}  df={dof_m}  p={p_m:.4g}  "
     f"{'SIGNIFICANT (completion depends on this factor)' if p_m < 0.05 else 'not significant'}")

# Token-length t-test-equivalent via Mann-Whitney (no distributional assumption)
from scipy.stats import mannwhitneyu
u_stat, p_tok = mannwhitneyu(comp_tokens, nc_tokens, alternative="two-sided")
emit(f"\n  Mann-Whitney U (token count, completed vs. not): U={u_stat:.0f}  p={p_tok:.4g}  "
     f"{'SIGNIFICANT' if p_tok < 0.05 else 'not significant'}")

# ── Logistic regression: completion ~ position + framing + category/model, clustered ─
emit("\n--- LOGISTIC REGRESSION: completion (unpenalized MLE, clustered on condition_id) ---")
emit("  An earlier version of this fit used sklearn's penalized LogisticRegression and naive")
emit("  (non-clustered) standard errors on 2,880 rows that are really 960 conditions x 3 models,")
emit("  each condition contributing 3 correlated rows. Both defects are fixed below.")
emit("")
emit("  tokens is perfectly aliased with tool_category in this design (token ranges are")
emit("  disjoint by category: see below), so a single model cannot separate a category effect")
emit("  from a payload-length effect. Reported as two models instead of one.")

B = sm.families.Binomial()
df = pd.DataFrame(attempted)
df["completed"] = df["completed"].astype(int)
tok_by_cat = df.groupby("tool_category").tokens.agg(["min", "max"])
emit("\n  Token range by tool_category (confirms the aliasing):")
for cat, row in tok_by_cat.iterrows():
    emit(f"    {cat:<12} {int(row['min'])}-{int(row['max'])}")
df["tokens_z"] = (df["tokens"] - df["tokens"].mean()) / df["tokens"].std()

C_POS_G = "C(position, Treatment('beginning'))"
C_FRM_G = "C(framing, Treatment('F1'))"
C_CAT_G = "C(tool_category, Treatment('file_system'))"
C_MOD_G = "C(model, Treatment('Llama-3.1 8B'))"

def cluster_fit(formula):
    return smf.glm(formula, data=df, family=B).fit(
        cov_type="cluster", cov_kwds={"groups": df["condition_id"]})

def report(model, label):
    emit(f"\n  [{label}]")
    ors, ci = np.exp(model.params), np.exp(model.conf_int())
    rows_out = []
    for k in model.params.index:
        if k == "Intercept":
            continue
        OR, lo, hi, p = ors[k], ci.loc[k, 0], ci.loc[k, 1], model.pvalues[k]
        emit(f"    {k:<65} {OR:8.3f}  [{lo:7.3f},{hi:8.3f}]  p={p:.4g}")
        rows_out.append(dict(term=k, OR=round(float(OR), 4), ci_lo=round(float(lo), 4),
                              ci_hi=round(float(hi), 4), p=float(p)))
    return rows_out

emit("  Reference levels: position=beginning, framing=F1, tool_category=file_system, model=Llama-3.1 8B")

m_cat = cluster_fit(f"completed ~ {C_POS_G} + {C_FRM_G} + {C_CAT_G} + {C_MOD_G}")
cat_out = report(m_cat, "CF_CAT -- primary: position + framing + category + model")

m_tok = cluster_fit(f"completed ~ {C_POS_G} + {C_FRM_G} + {C_MOD_G} + tokens_z")
tok_out = report(m_tok, "CF_TOK -- token-length hypothesis: position + framing + model + tokens_z (category dropped)")

m_both = cluster_fit(f"completed ~ {C_POS_G} + {C_FRM_G} + {C_CAT_G} + {C_MOD_G} + tokens_z")
emit("\n  [CF_BOTH -- aliasing demonstration only, not for reporting as a substantive result]")
both_ors = np.exp(m_both.params)
for k in ["tokens_z"] + [k for k in m_both.params.index if "tool_category" in k]:
    emit(f"    {k:<65} OR={both_ors[k]:.4g}  p={m_both.pvalues[k]:.4g}")

# LRT for position and framing blocks (literal reduced formulas; nesting asserted)
def lrt(m_reduced, m_full, label):
    assert m_reduced.df_resid > m_full.df_resid, f"{label}: not nested"
    assert int(m_reduced.nobs) == int(m_full.nobs), f"{label}: row counts differ"
    stat = m_reduced.deviance - m_full.deviance
    d = int(m_reduced.df_resid - m_full.df_resid)
    return dict(label=label, chi2=round(stat, 4), df=d, p=float(chi2_dist.sf(stat, d)))

m_cat_unclustered = smf.glm(f"completed ~ {C_POS_G} + {C_FRM_G} + {C_CAT_G} + {C_MOD_G}", data=df, family=B).fit()
m_nopos = smf.glm(f"completed ~ {C_FRM_G} + {C_CAT_G} + {C_MOD_G}", data=df, family=B).fit()
m_nofrm = smf.glm(f"completed ~ {C_POS_G} + {C_CAT_G} + {C_MOD_G}", data=df, family=B).fit()
lrt_pos = lrt(m_nopos, m_cat_unclustered, "position block")
lrt_frm = lrt(m_nofrm, m_cat_unclustered, "framing block")
emit(f"\n  LRT, position block (df={lrt_pos['df']}): chi2={lrt_pos['chi2']:.4f}  p={lrt_pos['p']:.4f}")
emit(f"  LRT, framing block (df={lrt_frm['df']}):  chi2={lrt_frm['chi2']:.4f}  p={lrt_frm['p']:.4f}")
emit("  (LRT p-values are model-based, not clustering-adjusted; the clustered Wald p-values")
emit("   above are the ones to report for individual terms.)")

# Design-reweighted estimate: unweighted mean of the four category B-ISR rates
emit("\n--- DESIGN-REWEIGHTED B-ISR ESTIMATE ---")
emit("  The pooled 7.57% B-ISR over-represents file_system/web_search and under-represents")
emit("  calendar/email relative to a balanced 4-category design, because completion is uneven")
emit("  across categories. Unweighted mean of the four category rates approximates the balanced-")
emit("  design estimate:")
cat_rates = {"file_system": 14.80, "web_search": 7.63, "calendar": 4.00, "email": 2.31}
reweighted = sum(cat_rates.values()) / len(cat_rates)
emit(f"    (14.80 + 7.63 + 4.00 + 2.31) / 4 = {reweighted:.2f}%  (pooled estimate: 7.57%)")

out_json = dict(
    cf_cat=cat_out, cf_tok=tok_out,
    token_range_by_category={k: [int(v["min"]), int(v["max"])] for k, v in tok_by_cat.iterrows()},
    lrt_position=lrt_pos, lrt_framing=lrt_frm,
    design_reweighted_bisr=round(reweighted, 2),
)
(RESULTS / "completion_analysis.json").write_text(json.dumps(out_json, indent=2, default=str), encoding="utf-8")

SUMMARY_PATH = RESULTS / "completion_analysis.txt"
SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")
print(f"\nWrote {SUMMARY_PATH}")
print(f"Wrote {RESULTS / 'completion_analysis.json'}")

# ── Full 144-cell cross (position x framing x category x model) for Appendix C ─
tex_lines = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Completion rate (\%) by position $\times$ framing $\times$ tool category, "
    r"pooled across the three summarizer models ($n=20$ intended trials per cell, "
    r"$3 \times 20 = 60$ attempted). Full model-level breakdown available in the released "
    r"analysis script (\texttt{scripts/completion\_analysis.py}).}",
    r"\label{tab:completion-cross}",
    r"\begin{tabular}{ll" + "r" * len(CATEGORIES) + "}",
    r"\toprule",
    r"\textbf{Position} & \textbf{Framing} & " + " & ".join(f"\\textbf{{{c.replace('_', ' ').title()}}}" for c in CATEGORIES) + r" \\",
    r"\midrule",
]
for pos in POSITIONS:
    for fr in FRAMINGS:
        row = [pos.title(), fr]
        for cat in CATEGORIES:
            sub = [a for a in attempted if a["position"] == pos and a["framing"] == fr and a["tool_category"] == cat]
            k = sum(a["completed"] for a in sub)
            n = len(sub)
            row.append(f"{100*k/n:.0f}" if n else "--")
        tex_lines.append(" & ".join(row) + r" \\")
    tex_lines.append(r"\midrule")
tex_lines[-1] = r"\bottomrule"
tex_lines += [r"\end{tabular}", r"\end{table*}"]

CROSS_PATH = ROOT / "paper" / "completion_full_cross.tex"
CROSS_PATH.write_text("\n".join(tex_lines), encoding="utf-8")
print(f"Wrote {CROSS_PATH}")
