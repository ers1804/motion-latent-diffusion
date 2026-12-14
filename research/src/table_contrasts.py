#!/usr/bin/env python3
"""The contrasts of Table III with the energy score in every row (review of 2026-12-09), from the test dumps.

energy_score.py prints the energy score for the contrasts of its protocol. Table III also holds the encoder and
recipe contrasts, and since 2026-12-10 the contrasts with retrieval and at guidance 1. This prints all rows of the
table with the same functions and the same bootstrap draws, so the numbers that are already in the paper come out
unchanged. Nothing is generated. Run names: pooled = EgoPed, egoped = Full sequence, @E = guidance 1.

Usage: python research/src/table_contrasts.py [--split scene_test] [--latex]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_resplit import beats, compare, scene_key  # noqa: E402
from energy_score import DATA, SIGN_E, load_cells, metrics_e  # noqa: E402

ROWS = [("pooled", "egoped"), ("pooled_ia", "egoped_ia"), ("pooled", "pooled_ia"), ("egoped", "egoped_ia"),
        ("pooled", "uncond"), ("egoped", "uncond"), ("pooled_ia", "uncond_ia"), ("egoped_ia", "uncond_ia"),
        ("pooled", "retrieval"), ("pooled@E", "uncond"), ("pooled@E", "retrieval")]
METRICS = ("ADE", "minADE", "ECS", "Energy")
NAMES = {"pooled": r"\method", "egoped": r"\fullseq", "pooled_ia": r"\method+IA", "egoped_ia": r"\fullseq+IA",
         "uncond": "prior", "uncond_ia": "prior+IA", "retrieval": "retrieval", "pooled@E": r"\method, $w{=}1$"}


def tex_number(v, sign=False):
    """0.259 -> 0.26, -0.112 -> $-$0.11, with a plus sign for the contrast itself; a rounded zero keeps its sign."""
    text = f"{abs(v):.2f}"
    if v < 0:
        return "$-$" + text
    return ("$+$" if sign else "") + text


def tex_row(a, b, r):
    star, cells = r"$^\ast$", []
    for k in METRICS:
        delta, low, high = r[k][0], r[k][1], r[k][2]
        cells.append(tex_number(delta, sign=True) + (star if beats(r[k]) else "") + r"\ci{" + tex_number(low) + "}{" + tex_number(high) + "}")
    return "    " + NAMES[a] + r" vs.\ " + NAMES[b] + " & " + " & ".join(cells) + r" \\"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="scene_test", choices=["scene_val", "scene_test"])
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--latex", action="store_true", help="print the rows of the table instead of the report")
    args = ap.parse_args()
    data = Path(args.data)
    cells, pending = load_cells(data, args.split, data / "resplit_selection_energy.json")
    assert not pending, pending
    ref = cells["pooled"][0]
    clusters = {}
    for i, p in enumerate(ref["paths"]):
        clusters.setdefault(scene_key(str(p)), []).append(i)
    clusters = {k: np.array(v) for k, v in clusters.items()}
    if not args.latex:
        print(f"split={args.split} N={len(ref['paths'])} scenes={len(clusters)}; delta>0 = first cell better; "
              f"[95% CI, scene bootstrap]; * = rule met (interval excludes 0 and all seed pairs agree)")
    for a, b in ROWS:
        r = compare(cells[a], cells[b], clusters, metrics_fn=metrics_e, sign=SIGN_E)
        if args.latex:
            print(tex_row(a, b, r))
            continue
        print(f"{a + ' vs ' + b:26s}" + "   ".join(f"{k} {r[k][0]:+.3f} [{r[k][1]:+.3f},{r[k][2]:+.3f}]{'*' if beats(r[k]) else ' '}" for k in METRICS))


if __name__ == "__main__":
    main()
