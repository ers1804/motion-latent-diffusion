#!/usr/bin/env python3
"""The four main models at every guidance of the first sweep, validation only (review of 2026-12-09).

Table II reports each model at the guidance that validation FID selects (EgoPed 15, Full sequence 15, EgoPed+IA 5,
Full sequence+IA 10), so a contrast between two rows can mix the model with the guidance. This prints the
validation scores of the selected checkpoints at 5, 10 and 15 and the contrasts at matched guidance under the
rule of the paper (95% scene-bootstrap interval excludes zero and all seed pairs agree in sign). No test dump at
another guidance exists and none is made. Protocol: research/review_action_plan_2026-12-10.md. CPU only.

File names: pooled = EgoPed, egoped = Full sequence.

Usage: python research/src/matched_guidance.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_resplit import SIGN, beats, cell_metrics, cell_of, compare, load, pick, scene_key  # noqa: E402

SPLIT = "scene_val"
GUIDANCE = (5, 10, 15)
CELLS = ("pooled", "egoped", "pooled_ia", "egoped_ia")
CONTRASTS = (("pooled", "egoped"), ("pooled_ia", "egoped_ia"),  # encoder at matched recipe
             ("pooled", "pooled_ia"), ("egoped", "egoped_ia"))  # recipe per encoder
METRICS = ("ADE", "minADE", "ECS", "BrierC")


def load_guidance(data, selection, w):
    """{cell: [runs]} of the selected checkpoints at guidance w, all on the same conditions."""
    cells, ref = {}, None
    for run, s in sorted(selection.items()):
        if cell_of(run) not in CELLS:
            continue
        m = load(data / f"ade_fde_{run}_ep{s['epoch']}_cfg{w}_{SPLIT}_k5.npz")
        ref = ref or m
        assert (m["paths"] == ref["paths"]).all() and (m["lens"] == ref["lens"]).all(), run
        cells.setdefault(cell_of(run), []).append(m)
    assert set(cells) == set(CELLS) and all(len(v) == 3 for v in cells.values()), {k: len(v) for k, v in cells.items()}
    return cells, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", default="research/data/resplit_selection.json")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent.parent / "data"))
    args = ap.parse_args()
    assert set(METRICS) <= set(SIGN)
    selection = pick(json.load(open(args.selection)), "rs1")
    selected = {cell_of(r): s["guidance"] for r, s in selection.items() if cell_of(r) in CELLS}
    for r, s in selection.items():  # one guidance per cell, the same for all its seeds
        assert cell_of(r) not in CELLS or s["guidance"] == selected[cell_of(r)], r

    by_w, paths = {}, None
    for w in GUIDANCE:
        by_w[w], ref = load_guidance(Path(args.data), selection, w)
        assert paths is None or (ref["paths"] == paths).all()
        paths = ref["paths"]
    clusters = {}
    for i, p in enumerate(paths):
        clusters.setdefault(scene_key(str(p)), []).append(i)
    clusters = {k: np.array(v) for k, v in clusters.items()}
    every = np.arange(len(paths))

    print(f"split={SPLIT} N={len(every)} scenes={len(clusters)}; three seeds per cell at the selected checkpoints; "
          f"guidance selected by validation FID: " + ", ".join(f"{c} {selected[c]}" for c in CELLS))
    print(f"\n{'cell':11s}{'w':>4s}" + "".join(f"{k:>9s}" for k in METRICS))
    for cell in CELLS:
        for w in GUIDANCE:
            r = cell_metrics(by_w[w][cell], every)
            print(f"{cell:11s}{w:4d}" + "".join(f"{r[k]:9.3f}" for k in METRICS) + ("   <- reported" if selected[cell] == w else ""))

    print("\ndelta>0 = first cell better; [95% CI, scene bootstrap]; * = rule met")
    for a, b in CONTRASTS:
        print(f"{a} vs {b}")
        settings = [(w, w) for w in GUIDANCE]
        if selected[a] != selected[b]:
            settings.append((selected[a], selected[b]))  # the contrast as Table III reads it, on validation
        for wa, wb in settings:
            r = compare(by_w[wa][a], by_w[wb][b], clusters)
            label = f"w={wa}" if wa == wb else f"w={wa} vs {wb} (as reported)"
            print(f"  {label:26s}" + "   ".join(f"{k} {r[k][0]:+.3f} [{r[k][1]:+.3f},{r[k][2]:+.3f}]{'*' if beats(r[k]) else ''}"
                                               for k in METRICS))


if __name__ == "__main__":
    main()
