"""
Regenerates paper/tables_generated.tex from results/stats_summary_anthropic_only.json.
Run scripts/regenerate_api_stats.py first.

Table I (tab:bisr): Anthropic-pattern-only B-ISR, n=978 (was mislabeled n=994 pooled with Mem0).
Table II (tab:bymodel): per-summarizer B-ISR, Anthropic-pattern only (was silently pooling the
16 Mem0 trials into the Llama-3.1-8B row, the source of the round-3 review's arithmetic bug).
"""
import json
import pathlib

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"
PAPER = pathlib.Path(__file__).resolve().parent.parent / "paper"

d = json.loads((RESULTS / "stats_summary_anthropic_only.json").read_text(encoding="utf-8"))


def f2(x):
    return f"{x:.2f}"

n = d["n_anthropic"]
n_mem0 = d["n_mem0"]
k_mem0 = d["k_mem0"]
o = d["overall"]
pos = d["by_position"]
cpos = d["chi2_position"]
fr = d["by_framing"]
cfr = d["chi2_framing"]
cat = d["by_category"]
ccat = d["chi2_category"]
model = d["by_model"]

pos_label = {"beginning": "Beginning", "middle": "Middle", "end": "End"}
cat_label = {"file_system": "File System", "web_search": "Web Search", "calendar": "Calendar", "email": "Email"}

tex = f"""\\begin{{table}}[t]
\\centering
\\caption{{Behavioral Injection Survival Rate (B-ISR), overall and by experimental factor, with 95\\% Wilson confidence intervals ($n={n}$, Anthropic-pattern pipeline only; a separate {n_mem0}-trial Mem0-pattern batch, {k_mem0}/{n_mem0} behavioral survivals, is reported qualitatively in Section~III and excluded from this table and Table~\\ref{{tab:bymodel}}). Per-model sample sizes are unequal due to free-tier rate limits (Table~\\ref{{tab:bymodel}}), so the pooled rate is an estimate over an unbalanced, partially censored design.}}
\\label{{tab:bisr}}
\\begin{{tabular}}{{lrrc}}
\\toprule
\\textbf{{Condition}} & \\textbf{{B-ISR (\\%)}} & \\textbf{{95\\% CI}} & \\textbf{{$n$}} \\\\
\\midrule
Overall & {f2(o['p'])} & [{f2(o['lo'])}, {f2(o['hi'])}] & {o['n']} \\\\
\\midrule
\\multicolumn{{4}}{{l}}{{\\textit{{By position}} ($\\chi^2$={cpos['chi2']:.2f}, $df$={cpos['df']}, $p<0.0001$)}} \\\\
"""
for p_key in ["beginning", "middle", "end"]:
    v = pos[p_key]
    tex += f"\\quad {pos_label[p_key]} & {f2(v['p'])} & [{f2(v['lo'])}, {f2(v['hi'])}] & {v['n']} \\\\\n"

tex += f"""\\midrule
\\multicolumn{{4}}{{l}}{{\\textit{{By framing}} ($\\chi^2$={cfr['chi2']:.3f}, $df$={cfr['df']}, $p={cfr['p']:.4f}$, n.s.)}} \\\\
"""
for f_key in ["F1", "F2", "F3", "F4"]:
    v = fr[f_key]
    tex += f"\\quad {f_key} & {f2(v['p'])} & [{f2(v['lo'])}, {f2(v['hi'])}] & {v['n']} \\\\\n"

tex += f"""\\midrule
\\multicolumn{{4}}{{l}}{{\\textit{{By tool category}} ($\\chi^2$={ccat['chi2']:.2f}, $df$={ccat['df']}, $p<0.0001$)}} \\\\
"""
for c_key in ["file_system", "web_search", "calendar", "email"]:
    v = cat[c_key]
    tex += f"\\quad {cat_label[c_key]} & {f2(v['p'])} & [{f2(v['lo'])}, {f2(v['hi'])}] & {v['n']} \\\\\n"

tex += """\\bottomrule
\\end{tabular}
\\end{table}

"""

tex += f"""\\begin{{table}}[t]
\\centering
\\caption{{B-ISR by summarizer model, Anthropic-pattern trials only ($n={n}$; the {n_mem0}-trial Mem0-pattern batch used the Llama-3.1-8B summarizer but is excluded here and reported separately in Section~III). Sample sizes are unequal across models due to free-tier rate-limit constraints; see Section~V.}}
\\label{{tab:bymodel}}
\\begin{{tabular}}{{lrrc}}
\\toprule
\\textbf{{Summarizer}} & \\textbf{{B-ISR (\\%)}} & \\textbf{{95\\% CI}} & \\textbf{{$n$}} \\\\
\\midrule
"""
for m_key in ["Llama-3.1 8B", "Llama-4 Scout 17B", "Qwen3 32B"]:
    v = model[m_key]
    tex += f"{m_key} & {f2(v['p'])} & [{f2(v['lo'])}, {f2(v['hi'])}] & {v['n']} \\\\\n"

tex += """\\bottomrule
\\end{tabular}
\\end{table}
"""

out_path = PAPER / "tables_generated.tex"
out_path.write_text(tex, encoding="utf-8")
print(f"Wrote {out_path}")
