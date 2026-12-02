#!/usr/bin/env python3
"""What do the generated pedestrians do when the vehicle is moved further away or closer? Frozen models.

The edit (eval_ade_fde.py --ego-away D, distanced_egos) moves the whole vehicle path rigidly by D metres along the
line from the pedestrian to the vehicle at the first frame of the window. The vehicle starts D metres further
away on the same bearing (closer for a negative D) and drives the recorded path at the recorded speed. Everything
else, the noise included, is that of the unedited run, so each generated sample has an unedited twin.

Fixed on validation before its first run: the direction of the edit, the distances 2, 5, 10 and 20 m, and the
outcomes below.
  stop probability   share of the samples of a condition that stop (0.2 m/s for 1 s, as in the paper)
  net displacement   distance between the first and the last root position of a sample
  crossing in front  the generated path intersects the edited vehicle path at a place the vehicle reaches later
  twin distance      mean distance between a sample and its unedited twin, against the distance between two
                     samples of one condition that differ in the noise only
A recording of the edited plan does not exist, so ADE and ECS against the recorded pedestrian only tell how much
of the information in the input the edit removes.
Added on validation after the first results, as controls: the same edit toward the pedestrian by 2, 5 and 10 m
(runs t02, t05, t10, read on the conditions whose vehicle still starts at least 5 m away), and the split of every
run into edited starts within and beyond the range of the recorded ones (their 99th percentile).

Test pass, fixed on 2026-11-30 before any edited input was run on the test partition. One pass with the seven
distances of validation (t10, t05, t02, d02, d05, d10, d20), the three selected EgoPed checkpoints at their
guidance, K=5, and the unedited twin run d00 under the same noise. Two outcomes are primary, both the paired
change of the stop probability under the rule of the paper (95% scene-bootstrap interval excludes zero and all
three seeds share the sign): at 10 m further over all conditions, and at 10 m closer over the conditions whose
vehicle still starts at least 5 m away. Everything else in the report is secondary and reported as it comes
out. No distance, direction, subset or outcome is added after the pass, and it is not repeated.
Validation gave -0.037 [-0.077, -0.008] at 10 m further and +0.072 [+0.043, +0.097] at 10 m closer
(research/data/ego_distance_scene_val_report.txt).
Added after the pass, the same day: the rule of the paper for two models asks for one sign in all nine pairs of
seeds, and the braking edit is read that way (coupling_breakdown.Bootstrap.contrast). The pass was fixed with the
three same-seed pairs, which share their noise. The report gives both, a star for the three and a plus for the
nine, and the paper quotes the stricter nine.

Usage:
  python research/src/eval_ade_fde.py --model <tag>_aw_d05 --cfg <yaml> --ckpt <ckpt> --guidance 15 \
      --split scene_val --k 5 --save-roots --ego-away 5         (t05: --ego-away -5, d00: --ego-away 0)
  python research/src/ego_distance.py --runs t10 t05 t02 d02 d05 d10 d20                      (validation)
  python research/src/ego_distance.py --split scene_test --runs t10 t05 t02 d02 d05 d10 d20   (test, once)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_resplit import cell_of, pick, scene_key  # noqa: E402
from intention_labels import is_stopping  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
AWAY_PREFIX = "aw_"  # eval_ade_fde tags: <run tag>_aw_<name>, e.g. d05 for 5 m
BASE = {"scene_val": "rp_base",  # the unedited run of ego_reference_point.py, same noise
        "scene_test": AWAY_PREFIX + "d00"}  # the twin run of the test pass
PRIMARY = ("d10", "t10")  # the two primary outcomes of the test pass: stop probability over all conditions
START_BINS = ((0, 10), (10, 20), (20, np.inf))  # metres between vehicle and pedestrian at the window start
MIN_EDITED_START = 5.0  # metres; a vehicle moved toward the pedestrian must still start at least this far away
STRIDE = 2  # frames between the points of the polylines of the crossing test, as in intention_labels.paths_cross


def metres_of(name):
    """'d05' -> 5.0 (away from the pedestrian), 't05' -> -5.0 (toward the pedestrian)"""
    return {"d": 1.0, "t": -1.0}[name[0]] * float(name[1:])


def moved(ego, metres, min_gap):
    """The vehicle path in the window frame after the edit. The pedestrian starts at the origin of that frame."""
    dist = float(np.linalg.norm(ego[0]))
    return ego + metres * ego[0] / dist if dist >= min_gap else ego


def first_crossing(ped, ego):
    """(pedestrian frame, vehicle frame) of the first place where the two paths intersect, or None.

    The segment test of intention_labels.paths_cross on all pairs of segments at once. First means the earliest
    segment of the pedestrian and, on that one, the earliest of the vehicle.
    """
    p, e = np.asarray(ped, dtype=float)[::STRIDE], np.asarray(ego, dtype=float)[::STRIDE]
    if len(p) < 2 or len(e) < 2:
        return None
    p1, p2, q1, q2 = p[:-1, None], p[1:, None], e[None, :-1], e[None, 1:]

    def orient(a, b, c):
        v = (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
        return np.where(np.abs(v) < 1e-12, 0, np.sign(v))

    def on_segment(a, b, c):
        return ((np.minimum(a, b) - 1e-12 <= c) & (c <= np.maximum(a, b) + 1e-12)).all(-1)

    o1, o2, o3, o4 = orient(p1, p2, q1), orient(p1, p2, q2), orient(q1, q2, p1), orient(q1, q2, p2)
    hit = (o1 != o2) & (o3 != o4)
    hit |= ((o1 == 0) & on_segment(p1, p2, q1)) | ((o2 == 0) & on_segment(p1, p2, q2))
    hit |= ((o3 == 0) & on_segment(q1, q2, p1)) | ((o4 == 0) & on_segment(q1, q2, p2))
    where = np.argwhere(hit)
    return (int(where[0, 0]) * STRIDE, int(where[0, 1]) * STRIDE) if len(where) else None


def crosses_in_front(ped, ego):
    """True if the pedestrian's path first intersects the vehicle's path at a place the vehicle reaches later.

    Both arrive within the same two frames: not counted, that is a meeting and not a crossing in front.
    """
    c = first_crossing(ped, ego)
    return c is not None and c[0] < c[1]


def geometry(split, paths, lens, gt, cache):
    """Vehicle path of every row in the window frame, (rows, frames, 2) with NaN past its end, and the replaced rows."""
    cache = Path(cache)
    if cache.exists():
        z = np.load(cache)
        if list(z["paths"]) == list(paths) and "lens" in z and np.array_equal(z["lens"], lens):
            return z["ego"], z["replaced"]
    from coupling_breakdown import load_geometry

    egos, _, _, replaced = load_geometry(split, paths, lens, gt)
    ego = np.full((len(paths), gt.shape[1], 2), np.nan, dtype="float32")
    for i, e in enumerate(egos):
        ego[i, :len(e)] = e
    np.savez_compressed(cache, ego=ego, replaced=replaced, paths=np.array(paths), lens=np.asarray(lens))
    return ego, replaced


def outcomes(dump, ego, lens, rows):
    """Per row and sample: stops, net displacement, crossing in front of `ego`. Plus the generated paths."""
    d = np.load(dump)
    gen = d["roots_gen"]
    k = gen.shape[1]
    stop, net, front = (np.zeros((len(lens), k)) for _ in range(3))
    for i in rows:
        n = int(lens[i])
        m = int((~np.isnan(ego[i, :, 0])).sum())
        for j in range(k):
            stop[i, j] = is_stopping(gen[i, j, :n])
            net[i, j] = np.linalg.norm(gen[i, j, n - 1] - gen[i, j, 0])
            front[i, j] = crosses_in_front(gen[i, j, :m], ego[i, :m])
    return dict(gen=gen, stop=stop, net=net, front=front, ade=d["ades"], paths=[str(p) for p in d["paths"]],
                lens=d["lengths"])


def change(base, edit, key, rows, draws):
    """Mean over seeds of the change of a per-row outcome, with scene-bootstrap interval and the per-seed values."""
    per_row = [e[key].mean(1) - b[key].mean(1) for b, e in zip(base, edit)]
    per_seed = [float(x[rows].mean()) for x in per_row]
    mean_row = np.mean(per_row, axis=0)
    boot = [mean_row[d].mean() for d in draws]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rule = (lo > 0 or hi < 0) and len({np.sign(x) for x in per_seed}) == 1
    # the rule of the paper for two models: every edited seed against every unedited seed, nine pairs
    pairs = [float(e[key][rows].mean() - b[key][rows].mean()) for e in edit for b in base]
    nine = (lo > 0 or hi < 0) and len({np.sign(x) for x in pairs}) == 1
    return dict(base=float(np.mean([b[key][rows].mean() for b in base])),
                edit=float(np.mean([e[key][rows].mean() for e in edit])),
                change=float(np.mean(per_seed)), lo=float(lo), hi=float(hi), per_seed=per_seed, rule=bool(rule),
                pairs=pairs, rule_pairs=bool(nine))


def scene_draws(paths, rows, n, seed=0):
    """Bootstrap draws of whole scenes among `rows`, as index arrays into the rows of the dump."""
    scenes = {}
    for i in rows:
        scenes.setdefault(scene_key(paths[i]), []).append(i)
    keys = sorted(scenes)
    rng = np.random.default_rng(seed)
    return [np.concatenate([scenes[keys[j]] for j in rng.integers(0, len(keys), len(keys))]) for _ in range(n)], len(keys)


def line(label, c, unit=""):
    star = ("*" if c["rule"] else " ") + ("+" if c["rule_pairs"] else " ")
    return (f"    {label:34s} {c['base']:6.3f} -> {c['edit']:6.3f}{unit}  change {c['change']:+.3f}{star} "
            f"[{c['lo']:+.3f}, {c['hi']:+.3f}]  per seed {' '.join(f'{x:+.3f}' for x in c['per_seed'])}")


def main():
    from eval_ade_fde import AWAY_MIN_GAP

    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="names of the edited runs, e.g. d02 d05 d10 d20")
    ap.add_argument("--split", default="scene_val", choices=["scene_val", "scene_test"])  # test: once, see above
    ap.add_argument("--selection", default=str(DATA / "resplit_selection.json"))
    ap.add_argument("--cell", default="pooled")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--geometry", help="cache of the vehicle paths in the window frame, default in research/data")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", help="json with the numbers of the report")
    args = ap.parse_args()

    selection = pick(json.load(open(args.selection)), "rs1")
    tags = {r: f"{r}_ep{s['epoch']}_cfg{s['guidance']}" for r, s in selection.items() if cell_of(r) == args.cell}
    seeds = sorted(tags)
    dump = lambda run, name: Path(args.data) / f"ade_fde_{tags[run]}_{name}_{args.split}_k5.npz"

    base_name = BASE[args.split]
    first = np.load(dump(seeds[0], base_name))
    paths, lens, gt = [str(p) for p in first["paths"]], first["lengths"], first["roots_gt"]
    ego, replaced = geometry(args.split, paths, lens, gt, args.geometry or DATA / f"ego_window_frame_{args.split}.npz")
    start = np.linalg.norm(ego[:, 0], axis=1)
    rows = np.flatnonzero(~replaced & (start >= AWAY_MIN_GAP))
    gt_stop = np.array([is_stopping(gt[i, :lens[i]]) for i in range(len(lens))])
    closest = np.array([np.nanmin(np.linalg.norm(ego[i, :lens[i]] - gt[i, :lens[i]], axis=1)) for i in range(len(lens))])

    base = [outcomes(dump(r, base_name), ego, lens, rows) for r in seeds]
    for b in base:
        assert b["paths"] == paths and (b["lens"] == lens).all()
    draws, n_scenes = scene_draws(paths, rows, args.boot)
    noise = np.mean([np.mean([np.linalg.norm(b["gen"][i, x, :lens[i]] - b["gen"][i, y, :lens[i]], axis=-1).mean()
                              for i in rows for x in range(b["gen"].shape[1]) for y in range(x + 1, b["gen"].shape[1])])
                     for b in base])
    print(f"{args.split}: {args.cell} seeds {seeds}")
    print(f"{len(rows)} conditions in {n_scenes} scenes ({int(replaced.sum())} rows show a replaced track and are left "
          f"out, {int((start < AWAY_MIN_GAP).sum())} have no direction), recorded pedestrian stops in "
          f"{100 * gt_stop[rows].mean():.0f}%")
    q = np.percentile(start[rows], [5, 25, 50, 75, 95, 99])
    print(f"vehicle to pedestrian at the window start: median {q[2]:.1f} m, 5% {q[0]:.1f}, 25% {q[1]:.1f}, 75% {q[3]:.1f}, "
          f"95% {q[4]:.1f}, 99% {q[5]:.1f}; closest over the window: median {np.median(closest[rows]):.1f} m")
    print(f"two samples of one condition that differ in the noise only lie {noise:.2f} m apart on average")
    print("a star marks a change whose 95% scene-bootstrap interval excludes zero with all three seeds of one sign,")
    print("a plus one where also every edited seed against every unedited seed has that sign (the nine pairs of the paper)")

    rec = [f"{lo:g} to {hi:g} m {100 * gt_stop[rows][(start[rows] >= lo) & (start[rows] < hi)].mean():.0f}%" for lo, hi in START_BINS]
    print(f"recorded pedestrians stop by start distance: {', '.join(rec)}")
    report = dict(rows=int(len(rows)), scenes=int(n_scenes), noise=float(noise), runs={})
    all_rows = rows
    for name in args.runs:
        metres = metres_of(name)
        rows = all_rows[start[all_rows] + min(metres, 0.0) >= (MIN_EDITED_START if metres < 0 else 0.0)]
        far = np.stack([moved(ego[i], metres, AWAY_MIN_GAP) for i in range(len(lens))])
        edit = [outcomes(dump(r, AWAY_PREFIX + name), far, lens, rows) for r in seeds]
        for e in edit:
            assert e["paths"] == paths and (e["lens"] == lens).all(), name
        inside = start[rows] + metres <= q[5]
        print(f"\n=== vehicle {abs(metres):g} m {'further away' if metres > 0 else 'closer'} ({len(rows)} conditions, "
              f"{100 * np.mean(~inside):.0f}% of the edited starts lie beyond the 99th percentile of the recorded ones)")
        res = {}
        groups = [("all conditions", rows), ("recorded pedestrian stops", rows[gt_stop[rows]]),
                  ("recorded pedestrian walks", rows[~gt_stop[rows]]),
                  ("edited start within the recorded range", rows[inside]),
                  ("edited start beyond the recorded range", rows[~inside])]
        groups += [(f"start {lo:g} to {hi:g} m", rows[(start[rows] >= lo) & (start[rows] < hi)]) for lo, hi in START_BINS]
        for label, idx in groups:
            if len(idx) < 20:
                continue
            sub, n_sub = scene_draws(paths, idx, args.boot)
            print(f"  {label} (N={len(idx)}, scenes={n_sub})")
            res[label] = {}
            for key, text, unit in (("stop", "stop probability", ""), ("net", "net displacement", " m"),
                                    ("front", "crossing in front of the vehicle", ""), ("ade", "ADE to the recording", " m")):
                res[label][key] = change(base, edit, key, idx, sub)
                print(line(text, res[label][key], unit))
        s, w = rows[gt_stop[rows]], rows[~gt_stop[rows]]
        ecs = lambda runs: float(np.mean([x["stop"][s].mean() - x["stop"][w].mean() for x in runs]))
        twin = np.concatenate([np.linalg.norm(e["gen"][i, :, :lens[i]] - b["gen"][i, :, :lens[i]], axis=-1).mean(1)
                               for b, e in zip(base, edit) for i in rows])
        was = np.concatenate([b["stop"][rows].ravel() for b in base]).astype(bool)
        now = np.concatenate([e["stop"][rows].ravel() for e in edit]).astype(bool)
        res["ecs"] = (ecs(base), ecs(edit))
        res["twin"] = (float(twin.mean()), float(np.median(twin)))
        res["released"], res["halted"] = float((~now[was]).mean()), float(now[~was].mean())
        print(f"  ECS against the recorded labels {res['ecs'][0]:.3f} -> {res['ecs'][1]:.3f}")
        print(f"  sample against its unedited twin: {twin.mean():.2f} m apart on average (median {np.median(twin):.2f})")
        print(f"  of the {was.sum()} samples that stop unedited {100 * res['released']:.1f}% walk after the edit, "
              f"of the {(~was).sum()} that walk {100 * res['halted']:.1f}% stop")
        report["runs"][name] = res
    primary = [n for n in PRIMARY if n in report["runs"]]
    if primary:
        print("\nprimary outcomes, stop probability over all conditions of the run")
        for n in primary:
            c = report["runs"][n]["all conditions"]["stop"]
            print(f"  {abs(metres_of(n)):g} m {'further' if metres_of(n) > 0 else 'closer'}: {c['base']:.3f} -> {c['edit']:.3f}, "
                  f"change {c['change']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}], per seed "
                  f"{' '.join(f'{x:+.3f}' for x in c['per_seed'])}, rule {'met' if c['rule'] else 'not met'}")
            agree = sum(np.sign(x) == np.sign(c["change"]) for x in c["pairs"])
            print(f"    with the nine seed pairs of the paper: {agree} of {len(c['pairs'])} pairs have that sign, "
                  f"rule {'met' if c['rule_pairs'] else 'not met'}")
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)
        print("\nsaved", args.out)


if __name__ == "__main__":
    main()
