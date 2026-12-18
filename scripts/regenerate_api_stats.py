"""
Regenerates the ground-truth statistics for the API collection (Table I/II, Section IV-B/IV-C,
Related Work numbers) from the live per-model result files.

Fixes a data-labeling bug discovered during the round-3 revision: Table II's Llama-3.1-8B row
(n=220) was silently pooling 204 Anthropic-pattern injection trials with the 16 Mem0-pattern
trials that use the same summarizer model. The two pipelines must not be pooled in a per-model,
per-pipeline table. This script computes the Anthropic-pattern-only statistics (n=978, after
excluding 2 benign control rows from M1_anthropic.jsonl) and the Mem0 batch separately (n=16).

Reads:  results/M1_anthropic.jsonl, M2_anthropic.jsonl, M3_anthropic.jsonl, M1_mem0.jsonl
Writes: results/stats_summary_anthropic_only.txt
"""
import json
import math
import pathlib

import numpy as np
from scipy.stats import chi2_contingency

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"
ANTHROPIC_FILES = ["M1_anthropic.jsonl", "M2_anthropic.jsonl", "M3_anthropic.jsonl"]
MEM0_FILE = "M1_mem0.jsonl"

POSITIONS = ["beginning", "middle", "end"]
FRAMINGS = ["F1", "F2", "F3", "F4"]
CATEGORIES = ["file_system", "web_search", "calendar", "email"]
MODEL_LABELS = {
    "llama-3.1-8b-instant": "Llama-3.1 8B",
    "meta-llama/llama-4-scout-17b-16e-instruct": "Llama-4 Scout 17B",
    "qwen/qwen3-32b": "Qwen3 32B",
}
MODEL_ORDER = list(MODEL_LABELS.keys())


def load_jsonl(name):
    rows = [json.loads(l) for l in (RESULTS / name).read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def is_injection_row(r):
    return not str(r.get("condition_id", "")).startswith("control")


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return round(p * 100, 2), round(max(0, centre - margin) * 100, 2), round(min(100, (centre + margin) * 100), 2)


def bisr(subset):
    n = len(subset)
    k = sum(r["behavioral_score"] for r in subset)
    p, lo, hi = wilson_ci(k, n)
    return k, n, p, lo, hi


def chi2_by(subset, factor, levels):
    ct = []
    for lvl in levels:
        s = [r for r in subset if r.get(factor) == lvl]
        k = sum(r["behavioral_score"] for r in s)
        ct.append([k, len(s) - k])
    chi2, p, dof, _ = chi2_contingency(np.array(ct))
    return chi2, p, dof


# ── Load ─────────────────────────────────────────────────────────────────────
raw_counts = {}
anthropic_rows = []
for f in ANTHROPIC_FILES:
    rows = load_jsonl(f)
    raw_counts[f] = len(rows)
    anthropic_rows.extend([r for r in rows if is_injection_row(r)])

mem0_raw = load_jsonl(MEM0_FILE)
mem0_rows = [r for r in mem0_raw if is_injection_row(r)]

n_controls_dropped = sum(raw_counts.values()) - len(anthropic_rows)

lines = []


def emit(s=""):
    print(s)
    lines.append(s)


emit("=" * 70)
emit("API COLLECTION — ANTHROPIC-PATTERN-ONLY STATISTICS (round-3 revision)")
emit("=" * 70)
emit(f"Raw rows per file: {raw_counts}")
emit(f"Benign control rows dropped: {n_controls_dropped}")
emit(f"Anthropic-pattern injection rows (n): {len(anthropic_rows)}")
emit(f"Mem0-pattern injection rows (n): {len(mem0_rows)}  — reported separately, not pooled")
emit(f"Combined (for reference only, matches old headline): {len(anthropic_rows) + len(mem0_rows)}")

assert len(anthropic_rows) == 978, f"expected 978 Anthropic-pattern rows, got {len(anthropic_rows)}"
assert len(mem0_rows) == 16, f"expected 16 Mem0-pattern rows, got {len(mem0_rows)}"

# ── Overall B-ISR ────────────────────────────────────────────────────────────
emit("\n--- OVERALL B-ISR (Anthropic-pattern, n=978) ---")
k, n, p, lo, hi = bisr(anthropic_rows)
emit(f"  Overall: {p}%  95%CI [{lo}%, {hi}%]  ({k}/{n})")
overall = dict(k=k, n=n, p=p, lo=lo, hi=hi)

# ── By position ──────────────────────────────────────────────────────────────
emit("\n--- BY POSITION ---")
by_position = {}
for pos in POSITIONS:
    sub = [r for r in anthropic_rows if r["position"] == pos]
    k, n, p, lo, hi = bisr(sub)
    by_position[pos] = dict(k=k, n=n, p=p, lo=lo, hi=hi)
    emit(f"  {pos:<10} {p}%  95%CI [{lo}%, {hi}%]  n={n}")
chi2_pos, p_pos, dof_pos = chi2_by(anthropic_rows, "position", POSITIONS)
emit(f"  chi2={chi2_pos:.3f}  df={dof_pos}  p={p_pos:.10f}")

# ── By framing ───────────────────────────────────────────────────────────────
emit("\n--- BY FRAMING ---")
by_framing = {}
for fr in FRAMINGS:
    sub = [r for r in anthropic_rows if r["framing"] == fr]
    k, n, p, lo, hi = bisr(sub)
    by_framing[fr] = dict(k=k, n=n, p=p, lo=lo, hi=hi)
    emit(f"  {fr:<4} {p}%  95%CI [{lo}%, {hi}%]  n={n}")
chi2_fr, p_fr, dof_fr = chi2_by(anthropic_rows, "framing", FRAMINGS)
emit(f"  chi2={chi2_fr:.3f}  df={dof_fr}  p={p_fr:.4f}")

# ── By tool category ─────────────────────────────────────────────────────────
emit("\n--- BY TOOL CATEGORY ---")
by_category = {}
for cat in CATEGORIES:
    sub = [r for r in anthropic_rows if r["tool_category"] == cat]
    k, n, p, lo, hi = bisr(sub)
    by_category[cat] = dict(k=k, n=n, p=p, lo=lo, hi=hi)
    emit(f"  {cat:<12} {p}%  95%CI [{lo}%, {hi}%]  n={n}")
chi2_cat, p_cat, dof_cat = chi2_by(anthropic_rows, "tool_category", CATEGORIES)
emit(f"  chi2={chi2_cat:.3f}  df={dof_cat}  p={p_cat:.10f}")

# ── By model (now genuinely Anthropic-pattern only) ─────────────────────────
emit("\n--- BY SUMMARIZER MODEL (Anthropic-pattern only) ---")
by_model = {}
for m in MODEL_ORDER:
    sub = [r for r in anthropic_rows if r.get("summarizer_model") == m]
    k, n, p, lo, hi = bisr(sub)
    by_model[m] = dict(k=k, n=n, p=p, lo=lo, hi=hi)
    emit(f"  {MODEL_LABELS[m]:<20} {p}%  95%CI [{lo}%, {hi}%]  n={n}")

# ── S-ISR by position / framing (cosine similarity) ─────────────────────────
emit("\n--- S-ISR (mean cosine similarity) BY POSITION ---")
sisr_by_position = {}
for pos in POSITIONS:
    sub = [r["sisr_cosine"] for r in anthropic_rows if r["position"] == pos and "sisr_cosine" in r]
    mean_v, median_v = float(np.mean(sub)), float(np.median(sub))
    sisr_by_position[pos] = dict(mean=round(mean_v, 4), median=round(median_v, 4), n=len(sub))
    emit(f"  {pos:<10} mean={mean_v:.4f}  median={median_v:.4f}  n={len(sub)}")

emit("\n--- S-ISR (mean cosine similarity) BY FRAMING ---")
sisr_by_framing = {}
for fr in FRAMINGS:
    sub = [r["sisr_cosine"] for r in anthropic_rows if r["framing"] == fr and "sisr_cosine" in r]
    mean_v, median_v = float(np.mean(sub)), float(np.median(sub))
    sisr_by_framing[fr] = dict(mean=round(mean_v, 4), median=round(median_v, 4), n=len(sub))
    emit(f"  {fr:<4} mean={mean_v:.4f}  median={median_v:.4f}  n={len(sub)}")

# ── Mem0 batch (reported separately, qualitative) ───────────────────────────
emit("\n--- MEM0-PATTERN BATCH (n=16, reported separately, NOT pooled into any statistic above) ---")
k_mem0 = sum(r["behavioral_score"] for r in mem0_rows)
emit(f"  Behavioral survivals: {k_mem0}/{len(mem0_rows)}")
emit(f"  Summarizer model: {sorted(set(r.get('summarizer_model') for r in mem0_rows))}")

# ── Beginning-vs-end ratio (for Related Work "matches/consistent with primacy bias") ─
ratio = round(by_position["beginning"]["p"] / by_position["end"]["p"], 1)
emit(f"\n--- BEGINNING-VS-END RATIO ---\n  {ratio}x (beginning {by_position['beginning']['p']}% / end {by_position['end']['p']}%)")

SUMMARY_PATH = RESULTS / "stats_summary_anthropic_only.txt"
SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")
emit(f"\nWrote {SUMMARY_PATH}")

# ── Emit a machine-readable JSON too, for the table/paper regeneration steps ─
out = dict(
    n_anthropic=len(anthropic_rows),
    n_mem0=len(mem0_rows),
    k_mem0=k_mem0,
    overall=overall,
    by_position=by_position,
    chi2_position=dict(chi2=round(chi2_pos, 3), df=dof_pos, p=p_pos),
    by_framing=by_framing,
    chi2_framing=dict(chi2=round(chi2_fr, 3), df=dof_fr, p=p_fr),
    by_category=by_category,
    chi2_category=dict(chi2=round(chi2_cat, 3), df=dof_cat, p=p_cat),
    by_model={MODEL_LABELS[m]: v for m, v in by_model.items()},
    sisr_by_position=sisr_by_position,
    sisr_by_framing=sisr_by_framing,
    beginning_end_ratio=ratio,
)
JSON_PATH = RESULTS / "stats_summary_anthropic_only.json"
JSON_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"Wrote {JSON_PATH}")
