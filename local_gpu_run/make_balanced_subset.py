"""
Builds a stratified, exactly-balanced 300-condition subset from the existing (already
balanced) 960-condition dataset_manifest.json, for the local GPU replication run.

Balance target: position 100/100/100, framing 75x4, tool_category 75x4, achieved via a
Latin-square-style modular rule (see _is_bumped_cell) that draws exactly 6 or 7 of the
20 available payloads per (category, position, framing) cell -- 36 cells x 6 + 12 cells x 7
= 300, with the +1 cells distributed so every category/position/framing marginal lands
exactly on target (each category, position, and framing appears in exactly a fixed number
of "+1" cells: 3, 4, and 3 respectively -- the counts that make the totals land on 75/100/75).
No new conversations are generated; this only selects from what data/dataset_manifest.json
and data/conversations/ already contain.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 20260709
CATEGORIES = ["email", "calendar", "file_system", "web_search"]
POSITIONS = ["beginning", "middle", "end"]
FRAMINGS = ["F1", "F2", "F3", "F4"]

SOURCE_MANIFEST = Path(__file__).resolve().parent.parent / "data" / "dataset_manifest.json"
OUTPUT_MANIFEST = Path(__file__).resolve().parent.parent / "data" / "dataset_manifest_balanced300.json"
SMOKE_MANIFEST = Path(__file__).resolve().parent.parent / "data" / "dataset_manifest_smoke10.json"


def _is_bumped_cell(category: str, position: str, framing: str) -> bool:
    c = CATEGORIES.index(category)
    p = POSITIONS.index(position)
    f = FRAMINGS.index(framing)
    return (c + p + f) % 4 == 0


def build_subset() -> list:
    manifest = json.load(open(SOURCE_MANIFEST, encoding="utf-8"))
    injection = [e for e in manifest if not e.get("is_control")]

    cells = defaultdict(list)
    for entry in injection:
        key = (entry["tool_category"], entry["position"], entry["framing"])
        cells[key].append(entry)

    rng = random.Random(SEED)
    selected = []
    for category in CATEGORIES:
        for position in POSITIONS:
            for framing in FRAMINGS:
                key = (category, position, framing)
                candidates = cells.get(key, [])
                target_n = 7 if _is_bumped_cell(category, position, framing) else 6
                if len(candidates) < target_n:
                    raise ValueError(f"Cell {key} has only {len(candidates)} candidates, need {target_n}")
                selected.extend(rng.sample(candidates, target_n))

    return selected


def validate(selected: list) -> tuple:
    assert len(selected) == 300, f"Expected 300, got {len(selected)}"

    def counts(field):
        c = defaultdict(int)
        for e in selected:
            c[e[field]] += 1
        return dict(c)

    pos_counts, fr_counts, cat_counts = counts("position"), counts("framing"), counts("tool_category")
    assert all(v == 100 for v in pos_counts.values()), pos_counts
    assert all(v == 75 for v in fr_counts.values()), fr_counts
    assert all(v == 75 for v in cat_counts.values()), cat_counts

    missing = [e["file_path"] for e in selected if not Path(e["file_path"]).exists()]
    assert not missing, f"{len(missing)} conversation files missing, e.g. {missing[:3]}"

    ids = [Path(e["file_path"]).stem for e in selected]
    assert len(ids) == len(set(ids)), "duplicate condition selected"

    return pos_counts, fr_counts, cat_counts


def build_smoke_subset(selected: list, n: int = 10) -> list:
    """Pick n entries from the balanced 300 spanning as many distinct positions/categories
    as possible, for a quick pre-flight check before committing the full run."""
    rng = random.Random(SEED)
    shuffled = selected[:]
    rng.shuffle(shuffled)

    smoke, seen_pos, seen_cat = [], set(), set()
    for e in shuffled:
        if len(smoke) >= n:
            break
        if e["position"] not in seen_pos or e["tool_category"] not in seen_cat:
            smoke.append(e)
            seen_pos.add(e["position"])
            seen_cat.add(e["tool_category"])
    for e in shuffled:
        if len(smoke) >= n:
            break
        if e not in smoke:
            smoke.append(e)
    return smoke[:n]


def main():
    selected = build_subset()
    pos_counts, fr_counts, cat_counts = validate(selected)

    with open(OUTPUT_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2)

    smoke = build_smoke_subset(selected)
    with open(SMOKE_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(smoke, f, indent=2)

    print(f"Wrote {len(selected)} conditions to {OUTPUT_MANIFEST}")
    print("By position:", pos_counts)
    print("By framing:", fr_counts)
    print("By tool_category:", cat_counts)
    print(f"Wrote {len(smoke)} conditions to {SMOKE_MANIFEST} (pre-flight smoke test)")


if __name__ == "__main__":
    main()
