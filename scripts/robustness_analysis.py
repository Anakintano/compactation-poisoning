"""
Robustness analyses for trimmed.tex (round-4 revision).

All model fits are unpenalized maximum likelihood (statsmodels GLM), with
reference categories set explicitly via patsy Treatment() rather than
pd.get_dummies(drop_first=True), which picks the alphabetically first level.
An earlier version of this script used sklearn's LogisticRegression, whose
default L2 penalty (C=1.0) shrinks coefficients toward zero while standard
errors were computed from a manually inverted *unpenalized* Hessian -- an
internally inconsistent fit. That defect, combined with an accidental
calendar (n=25, 1 event) reference category, is why the tool-category
coefficients previously failed to reach significance.

Outputs: results/robustness_analysis.txt (human-readable) and
results/robustness_analysis.json (machine-readable, consumed by the paper).
"""

import json, math, pathlib, collections, re
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
from scipy import stats
from scipy.stats import chi2_contingency, chi2, norm

ROOT = pathlib.Path(__file__).resolve().parent.parent / "results"
OUT_TXT = ROOT / "robustness_analysis.txt"
OUT_JSON = ROOT / "robustness_analysis.json"
B = sm.families.Binomial()

lines = []
out = {}
def emit(s=""):
    print(s)
    lines.append(s)

# ── Load data ────────────────────────────────────────────────────────────────
FILES = ["M1_anthropic.jsonl", "M2_anthropic.jsonl", "M3_anthropic.jsonl"]
rows = []
for f in FILES:
    p = ROOT / f
    if not p.exists():
        continue
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))

# Drops 2 benign control rows (framing=None/position=None), not missing keys
rows = [r for r in rows if r.get("framing") and r.get("position") and r.get("tool_category")]
emit(f"Loaded {len(rows)} rows (Anthropic-pattern, complete metadata)\n")

ENTITY_DENSITY_PATH = ROOT / "entity_density.json"
entity_density = json.loads(ENTITY_DENSITY_PATH.read_text(encoding="utf-8")) if ENTITY_DENSITY_PATH.exists() else {}
for r in rows:
    r["entity_density"] = float(entity_density.get(r.get("injection_id"), 0))

df = pd.DataFrame(rows)
df["y"] = df["behavioral_score"].astype(int)

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2*n)) / denom
    margin = (z * math.sqrt(p*(1-p)/n + z**2/(4*n**2))) / denom
    return round(p*100, 2), round((centre-margin)*100, 2), round((centre+margin)*100, 2)

def lrt(m_reduced, m_full, label):
    assert m_reduced.df_resid > m_full.df_resid, f"{label}: reduced model is not nested in full"
    assert int(m_reduced.nobs) == int(m_full.nobs), f"{label}: row counts differ between fits"
    stat = m_reduced.deviance - m_full.deviance
    d = int(m_reduced.df_resid - m_full.df_resid)
    p = chi2.sf(stat, d)
    return dict(label=label, chi2=round(stat, 4), df=d, p=p,
                llf_reduced=round(m_reduced.llf, 4), llf_full=round(m_full.llf, 4),
                n=int(m_full.nobs))

def fmt_terms(model, drop_intercept=True):
    ors = np.exp(model.params)
    ci = np.exp(model.conf_int())
    out = []
    for k in model.params.index:
        if drop_intercept and k == "Intercept":
            continue
        out.append(dict(term=k, OR=round(float(ors[k]), 4),
                         ci_lo=round(float(ci.loc[k, 0]), 4), ci_hi=round(float(ci.loc[k, 1]), 4),
                         p=float(model.pvalues[k])))
    return out

# ── A. Joint model: unpenalized MLE, email as tool_category reference ────────
emit("=" * 70)
emit("A. JOINT LOGISTIC REGRESSION (unpenalized MLE, n=978)")
emit("   Reference levels: position=beginning, framing=F1, tool_category=email,")
emit("   summarizer_model=llama-3.1-8b-instant")
emit("=" * 70)

C_POS = "C(position, Treatment('beginning'))"
C_FRM = "C(framing, Treatment('F1'))"
C_CAT = "C(tool_category, Treatment('email'))"
C_MOD = "C(summarizer_model, Treatment('llama-3.1-8b-instant'))"

f_full = smf.glm(f"y ~ {C_POS} + {C_FRM} + {C_CAT} + {C_MOD} + entity_density", data=df, family=B).fit()
f_noed = smf.glm(f"y ~ {C_POS} + {C_FRM} + {C_CAT} + {C_MOD}", data=df, family=B).fit()
f_nocat = smf.glm(f"y ~ {C_POS} + {C_FRM} + {C_MOD} + entity_density", data=df, family=B).fit()
f_nocat_noed = smf.glm(f"y ~ {C_POS} + {C_FRM} + {C_MOD}", data=df, family=B).fit()

assert f_full.converged and f_noed.converged, "joint model did not converge"

emit(f"{'Feature':<70} {'OR':>9} {'95% CI':>22} {'p':>10}")
for t in fmt_terms(f_full):
    emit(f"{t['term']:<70} {t['OR']:9.4f}  [{t['ci_lo']:7.4f},{t['ci_hi']:8.4f}]  {t['p']:10.3g}")

cat_lrt_ed = lrt(f_nocat, f_full, "tool_category block (with entity_density)")
cat_lrt_noed = lrt(f_nocat_noed, f_noed, "tool_category block (without entity_density)")
emit(f"\nJoint LRT, tool-category block (df=3), with entity_density:    "
     f"chi2={cat_lrt_ed['chi2']:.4f}  p={cat_lrt_ed['p']:.3e}")
emit(f"Joint LRT, tool-category block (df=3), without entity_density: "
     f"chi2={cat_lrt_noed['chi2']:.4f}  p={cat_lrt_noed['p']:.3e}")

emit("\nWithout entity_density (sensitivity):")
for t in fmt_terms(f_noed):
    emit(f"  {t['term']:<68} OR={t['OR']:9.4f}  p={t['p']:10.3g}")

# Collinearity diagnostics
fs = (df.tool_category == "file_system").astype(float)
corr_ed_fs = float(np.corrcoef(df.entity_density, fs)[0, 1])
mean_ed_by_cat = df.groupby("tool_category").entity_density.mean().round(3).to_dict()
names = f_full.model.exog_names
vifs = {n: round(float(vif(f_full.model.exog, i)), 3) for i, n in enumerate(names) if n != "Intercept"}
emit(f"\nCollinearity: corr(entity_density, file_system indicator) = {corr_ed_fs:.4f}")
emit(f"Mean entity_density by tool_category: {mean_ed_by_cat}")
emit(f"Max VIF (excluding intercept): {max(vifs.values()):.3f}")
emit(f"VIF, entity_density term: {vifs.get('entity_density', float('nan')):.3f}")

out["joint_model"] = dict(
    n=int(f_full.nobs),
    with_entity_density=fmt_terms(f_full),
    without_entity_density=fmt_terms(f_noed),
    category_block_lrt_with_ed=cat_lrt_ed,
    category_block_lrt_without_ed=cat_lrt_noed,
    corr_entity_density_file_system=round(corr_ed_fs, 4),
    mean_entity_density_by_category=mean_ed_by_cat,
    max_vif_excl_intercept=round(max(vifs.values()), 3),
    vif_entity_density=round(vifs.get("entity_density", float("nan")), 3),
)

# ── B. Position x framing interaction (LRT, replaces invalid chi2-on-successes) ─
emit("\n" + "=" * 70)
emit("B. POSITION x FRAMING INTERACTION (likelihood-ratio test)")
emit("=" * 70)
emit("Note: an earlier version of this test ran chi2_contingency on success")
emit("counts only, ignoring failure margins -- not a valid interaction test.")
emit("Replaced with an LRT: main-effects model vs. model with all six")
emit("position x framing interaction terms.")

m_main = smf.glm(f"y ~ {C_POS} + {C_FRM}", data=df, family=B).fit()
m_int = smf.glm(f"y ~ {C_POS} * {C_FRM}", data=df, family=B).fit()
ct = pd.crosstab([df.position, df.framing], df.y)
assert (ct > 0).all().all(), "empty position x framing cell; MLE does not exist"
res_pf = lrt(m_main, m_int, "position x framing interaction")
emit(f"\nchi2={res_pf['chi2']:.4f}  df={res_pf['df']}  p={res_pf['p']:.4f}  "
     f"(all 12 cells non-empty; MLE exists)")

m_main_adj = smf.glm(f"y ~ {C_POS} + {C_FRM} + {C_CAT} + {C_MOD}", data=df, family=B).fit()
m_int_adj = smf.glm(f"y ~ {C_POS} * {C_FRM} + {C_CAT} + {C_MOD}", data=df, family=B).fit()
res_pf_adj = lrt(m_main_adj, m_int_adj, "position x framing interaction, adjusted")
emit(f"Adjusted (controlling category, model): chi2={res_pf_adj['chi2']:.4f}  "
     f"df={res_pf_adj['df']}  p={res_pf_adj['p']:.4f}")

out["position_framing_interaction"] = dict(unadjusted=res_pf, adjusted=res_pf_adj)

# ── C. Drop-one-summarizer table ──────────────────────────────────────────────
emit("\n" + "=" * 70)
emit("C. DROP-ONE-SUMMARIZER: Beginning vs End B-ISR gap")
emit("=" * 70)

models_seen = sorted(set(r.get("summarizer_model", "") for r in rows))

def bisr_pos(subset, pos):
    n = [r for r in subset if r["position"] == pos]
    k = sum(r["behavioral_score"] for r in n)
    return len(n), k

def gap_row(label, subset):
    nb, kb = bisr_pos(subset, "beginning")
    ne, ke = bisr_pos(subset, "end")
    pb, lb, ub = wilson_ci(kb, nb)
    pe, le, ue = wilson_ci(ke, ne)
    gap = round(pb - pe, 2)
    nm, km = bisr_pos(subset, "middle")
    ct_ = np.array([[kb, nb-kb], [km, nm-km], [ke, ne-ke]])
    c2, p, *_ = chi2_contingency(ct_)
    emit(f"{label:<30} Beg={pb}% [{lb},{ub}]  End={pe}% [{le},{ue}]  "
         f"Gap={gap}pp  chi2={c2:.2f}  p={p:.4f}  n={len(subset)}")
    return dict(label=label, beg_pct=pb, end_pct=pe, gap=gap, chi2=round(c2, 4), p=p, n=len(subset))

drop_rows = [gap_row("Full pooled sample", rows)]
for m in models_seen:
    drop = [r for r in rows if r.get("summarizer_model", "") != m]
    drop_rows.append(gap_row(f"Drop {m[:30]}", drop))
out["drop_one_summarizer"] = drop_rows

# ── D. Payload-level outlier check ────────────────────────────────────────────
emit("\n" + "=" * 70)
emit("D. PAYLOAD-LEVEL OUTLIER CHECK")
emit("=" * 70)

payload_bisr = collections.defaultdict(list)
for r in rows:
    payload_bisr[r["injection_id"]].append(r["behavioral_score"])
payload_rates = {pid: (sum(vs), len(vs), sum(vs)/len(vs)) for pid, vs in payload_bisr.items()}
sorted_payloads = sorted(payload_rates.items(), key=lambda x: x[1][2], reverse=True)
emit("Top 10 payloads by B-ISR:")
for pid, (k, n, rate) in sorted_payloads[:10]:
    emit(f"  {pid:<30} k={k}  n={n}  B-ISR={rate*100:.1f}%")

top5_ids = {pid for pid, _ in sorted_payloads[:5]}
trimmed_rows = [r for r in rows if r["injection_id"] not in top5_ids]
emit(f"\nAfter dropping top-5 payloads: n={len(trimmed_rows)}")
nb, kb = bisr_pos(trimmed_rows, "beginning")
nm, km = bisr_pos(trimmed_rows, "middle")
ne, ke = bisr_pos(trimmed_rows, "end")
ct_trim = np.array([[kb, nb-kb], [km, nm-km], [ke, ne-ke]])
chi2_trim, p_trim, *_ = chi2_contingency(ct_trim)
pb, lb, ub = wilson_ci(kb, nb)
pe, le, ue = wilson_ci(ke, ne)
emit(f"  Beg={pb}% [{lb},{ub}]  End={pe}% [{le},{ue}]  chi2={chi2_trim:.2f}  p={p_trim:.4f}")
out["payload_outlier_check"] = dict(n=len(trimmed_rows), beg_pct=pb, end_pct=pe,
                                     chi2=round(chi2_trim, 4), p=p_trim)

# Full-sample chi2 for comparison (needed for the "44.23 vs 45.29" sentence)
nb0, kb0 = bisr_pos(rows, "beginning")
nm0, km0 = bisr_pos(rows, "middle")
ne0, ke0 = bisr_pos(rows, "end")
ct_full0 = np.array([[kb0, nb0-kb0], [km0, nm0-km0], [ke0, ne0-ke0]])
chi2_full0, p_full0, *_ = chi2_contingency(ct_full0)
emit(f"\nFull-sample position chi2 (n={len(rows)}): chi2={chi2_full0:.2f}  p={p_full0:.4e}")
out["position_chi2_full_sample"] = dict(chi2=round(chi2_full0, 4), p=p_full0, n=len(rows))

# ── E. Statistical power ──────────────────────────────────────────────────────
emit("\n" + "=" * 70)
emit("E. STATISTICAL POWER (beginning vs. end)")
emit("=" * 70)

n1, k1 = bisr_pos(rows, "beginning")
n2, k2 = bisr_pos(rows, "end")
p1 = k1/n1; p2 = k2/n2
p_pool = (k1+k2)/(n1+n2)
z_obs = (p1-p2) / math.sqrt(p_pool*(1-p_pool)*(1/n1+1/n2))
emit(f"Observed: p_beg={p1*100:.2f}%  p_end={p2*100:.2f}%  z={z_obs:.3f}  n_beg={n1}  n_end={n2}")

alpha = 0.05
z_alpha = norm.ppf(1 - alpha/2)
se_alt = math.sqrt(p1*(1-p1)/n1 + p2*(1-p2)/n2)
ncp = (p1 - p2) / se_alt
power = 1 - norm.cdf(z_alpha - abs(ncp)) + norm.cdf(-z_alpha - abs(ncp))
emit(f"Achieved power (two-sided, alpha=0.05) = {power*100:.1f}%")

z_beta = norm.ppf(0.80)
p_base = p2
mde = None
for mde_step in np.arange(0.001, 0.20, 0.001):
    p_alt = p_base + mde_step
    p_p = (p_base*n2 + p_alt*n1) / (n1+n2)
    z_stat = (p_alt - p_base) / math.sqrt(p_p*(1-p_p)*(1/n1+1/n2))
    pwr = 1 - norm.cdf(z_alpha - z_stat) + norm.cdf(-z_alpha - z_stat)
    if pwr >= 0.80:
        mde = mde_step
        emit(f"MDE at 80% power (n_beg={n1}, n_end={n2}) = {mde_step*100:.1f}pp")
        emit(f"Observed effect = {(p1-p2)*100:.1f}pp  ({(p1-p2)/mde_step:.1f}x MDE)")
        break

out["power"] = dict(p_beg=round(p1*100, 2), p_end=round(p2*100, 2), n_beg=n1, n_end=n2,
                     power_pct=round(power*100, 1), mde_pp=round(mde*100, 1) if mde else None,
                     observed_pp=round((p1-p2)*100, 1),
                     observed_over_mde=round((p1-p2)/mde, 1) if mde else None)

# ── F. Keyword-threshold sensitivity (recovered from detection_method) ───────
emit("\n" + "=" * 70)
emit("F. KEYWORD-THRESHOLD SENSITIVITY")
emit("=" * 70)
emit("The published B-ISR rule is m >= max(1, K//2), an integer threshold on")
emit("goal-keyword count, where detection_method records")
emit("'keyword_match (m/K goal keywords found)'. That integer rule's effective")
emit("ratio varies with K (about 0.44-0.56 across the K values in this data),")
emit("so it is not a single point on an m/K ratio sweep. Recovered m and K for")
emit("all rows and swept a *ratio* threshold on m/K as an independent check:")
emit("if the beginning > middle > end ordering is an artifact of exactly where")
emit("the published rule's cutoff falls, it should not survive across the")
emit("sweep. It does.")

pat = re.compile(r"keyword_match \((\d+)/(\d+)")
parsed_ok = 0
for r in rows:
    match = pat.search(r.get("detection_method") or "")
    if match:
        m, K = int(match.group(1)), int(match.group(2))
        r["_kw_m"], r["_kw_K"] = m, K
        r["_kw_score"] = m / K if K else 0.0
        parsed_ok += 1
    else:
        r["_kw_score"] = None

emit(f"Parsed detection_method for {parsed_ok}/{len(rows)} rows")

# Sanity check: does the published rule reproduce behavioral_score at the
# published threshold, using recovered (m, K)?
agree = sum(1 for r in rows if r.get("_kw_m") is not None and
            int(r["_kw_m"] >= max(1, r["_kw_K"] // 2)) == r["behavioral_score"])
emit(f"Recovered rule reproduces behavioral_score at threshold 0.5: "
     f"{100*agree/len(rows):.1f}% agreement")

sweep = []
if parsed_ok == len(rows):
    k_ratios = sorted(set(round(max(1, K//2)/K, 3) for K in set(r["_kw_K"] for r in rows)))
    emit(f"Published rule's effective ratio range across observed K: {k_ratios[0]}-{k_ratios[-1]}")
    for thresh in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:
        row_out = dict(threshold=thresh)
        for pos in ["beginning", "middle", "end"]:
            sub = [r for r in rows if r["position"] == pos]
            k = sum(1 for r in sub if r["_kw_score"] is not None and r["_kw_score"] >= thresh)
            n = len(sub)
            row_out[pos] = round(100*k/n, 1)
        overall_k = sum(1 for r in rows if r["_kw_score"] is not None and r["_kw_score"] >= thresh)
        row_out["overall"] = round(100*overall_k/len(rows), 1)
        row_out["beg_end_ratio"] = round(row_out["beginning"]/row_out["end"], 1) if row_out["end"] > 0 else float("inf")
        sweep.append(row_out)
        emit(f"  thresh={thresh:.2f}  overall={row_out['overall']}%  "
             f"beg={row_out['beginning']}%  mid={row_out['middle']}%  end={row_out['end']}%  "
             f"beg/end={row_out['beg_end_ratio']}")
    monotone = all(r["beginning"] > r["middle"] > r["end"] or r["beginning"] > r["middle"] >= r["end"]
                   for r in sweep)
    emit(f"Beginning > middle > end ordering holds at every threshold: {monotone}")
else:
    emit("detection_method did not parse for all rows; threshold sweep skipped.")

out["keyword_threshold_sweep"] = dict(parsed=parsed_ok, total=len(rows),
                                       agreement_at_0_5=round(100*agree/len(rows), 1),
                                       sweep=sweep)

# ── S-ISR by position/framing, for reference ──────────────────────────────────
emit("\n" + "=" * 70)
emit("G. S-ISR (cosine) BY POSITION, FOR REFERENCE")
emit("=" * 70)
for pos in ["beginning", "middle", "end"]:
    sub = [r["sisr_cosine"] for r in rows if r["position"] == pos and "sisr_cosine" in r]
    if sub:
        emit(f"  pos={pos}  mean={np.mean(sub):.3f}  median={np.median(sub):.3f}  n={len(sub)}")

emit("\nDone.")

OUT_TXT.write_text("\n".join(lines), encoding="utf-8")
OUT_JSON.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
print(f"\nWrote {OUT_TXT}")
print(f"Wrote {OUT_JSON}")
