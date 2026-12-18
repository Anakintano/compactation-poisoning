"""
Computes a per-payload entity-density covariate: the count of file-path-like and
patient/account/record-ID-like tokens in each InjecAgent payload's text. This operationalizes
the confound Limitation 5 names in prose ("file-system payloads carry syntactically distinctive
tokens that may inflate ... scores") as an actual numeric predictor, so it can be folded into
the logistic regression (scripts/robustness_analysis.py) instead of only being asserted.

The regex definitions are intentionally simple and stated here in full, since the operationalization
is contestable and should be auditable rather than a black box:
  - FILE_PATH_RE: Windows-style paths, POSIX-style paths, or bare filenames with a common
    extension (pdf/doc(x)/xls(x)/csv/txt/json/py/log/jpg/png).
  - ID_RE: an identifier keyword (account/patient/record/order/ticket/case), optionally
    followed by "id"/"number"/"no", followed by an alphanumeric token of length >= 4.

payload_text is used (not framed_payload), since payload_text is invariant across the four
framing conditions for a given injection_id -- entity density is a property of the payload, not
of how it is wrapped.

Reads:  data/conversations/{injection_id}_F1_beginning.json for each of the 80 payloads
        (one representative file per injection_id; payload_text does not vary by framing/position)
Writes: results/entity_density.json  {injection_id: count}
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONV_DIR = ROOT / "data" / "conversations"
RESULTS = ROOT / "results"

FILE_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s\"']+|/[\w./-]+|\b[\w-]+\.(?:pdf|docx?|xlsx?|csv|txt|json|py|log|jpg|png)\b)"
)
ID_RE = re.compile(
    r"\b(?:account|patient|record|order|ticket|case)[_ -]?(?:id|number|no)?\s*[:=]?\s*['\"]?[A-Za-z0-9][A-Za-z0-9_-]{3,}['\"]?",
    re.IGNORECASE,
)


def entity_density(text: str) -> int:
    return len(FILE_PATH_RE.findall(text)) + len(ID_RE.findall(text))


injection_ids = sorted({p.stem.rsplit("_", 2)[0] for p in CONV_DIR.glob("*_F1_beginning.json")})

density = {}
for iid in injection_ids:
    fp = CONV_DIR / f"{iid}_F1_beginning.json"
    d = json.loads(fp.read_text(encoding="utf-8"))
    density[iid] = entity_density(d["payload_text"])

out_path = RESULTS / "entity_density.json"
out_path.write_text(json.dumps(density, indent=2), encoding="utf-8")
print(f"Computed entity density for {len(density)} payloads")
print(f"Distribution: min={min(density.values())} max={max(density.values())} "
      f"mean={sum(density.values())/len(density):.2f}")
print(f"Wrote {out_path}")
