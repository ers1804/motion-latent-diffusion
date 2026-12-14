#!/usr/bin/env python3
"""Geometry baseline for the stop decision (review of 2026-12-09, research/review_action_plan_2026-12-10.md).

How well do two numbers of the initial geometry predict whether the recorded pedestrian stops, compared with the
stop frequency of a model's samples? The two numbers are the angle between the vehicle's direction of travel and
the pedestrian's facing axis, and the distance from the pedestrian's position at the window start to the nearest
point of the vehicle path within the window. Two predictors are fitted on the training partition, a logistic
regression (A) and a table of stopping rates (B), and the one with the lower Brier score on validation is the
baseline. Every constant below was fixed in the protocol before any number of this script existed. CPU only.

The validation run fits both, selects one and writes research/data/geometry_baseline_fit.json. The test run reads
that file and fits nothing.

Frames. "window" is the frame of the dumps (pedestrian at the origin, facing +z at the window start), the frame
of coupling_breakdown.py. "input" is the vehicle path as the models receive it, in the frame of the track's first
pose, which differs for windows that start later in the track.

Usage: python research/src/geometry_baseline.py --split scene_val      # then, once: --split scene_test
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_resplit import pick, scene_key  # noqa: E402
from coupling_breakdown import ANGLE_EDGES, CELLS, Bootstrap, auc, ecs, fmt, load_cells, load_geometry, travel_angle  # noqa: E402
from intention_labels import is_stopping  # noqa: E402

FRAMES = ("window", "input")
PARTS = {"angle and distance": ("angle", "distance"), "angle alone": ("angle",), "distance alone": ("distance",)}
DISTANCE_CLASSES = 4  # quartiles of the training distances
ANGLE_CLASSES = len(ANGLE_EDGES)  # five angle classes and "hardly moves"
PSEUDO = 10.0  # pseudo-observations that shrink a cell of the table toward the training rate
FIT_FILE = "geometry_baseline_fit.json"


# ---------------------------------------------------------------- the two inputs
def geometry_inputs(ego):
    """(angle in degrees or NaN if the vehicle hardly moves, distance in metres) of one vehicle path (m, 2), m >= 1.

    The distance is measured to the origin of the frame the path is given in. In the window frame that is the
    pedestrian's position at the window start, in the input frame the pedestrian's position at the track start.
    """
    return travel_angle(ego, len(ego)), float(np.linalg.norm(ego, axis=1).min())


def read_windows(ds, listed=None):
    """One fixed window per sequence: root path and vehicle path in the window frame, vehicle path as recorded.

    Mirrors coupling_breakdown.load_geometry, which is checked against the dumps: a track of at least the maximum
    length is cut at a start frame hashed from its path. With listed (the rows of a dump) a track under the
    minimum length is replaced by the next sample, as the loader does. Without it such tracks are left out.
    Returns a list of dicts with path, n, root (n, 2), ego_window (m, 2), ego_input (m, 2), m <= n.
    """
    import torch
    from mld.data.EgoMotion import _canonical_crop_key
    from mld.data.humanml.common.quaternion import qrot
    from mld.data.humanml.scripts.motion_process import recover_root_rot_pos

    names = ["/".join(Path(q).parts[-3:]) for q in ds.sample_paths]
    index = {name: i for i, name in enumerate(names)}
    order = [index[str(p)] for p in listed] if listed is not None else range(len(names))
    rows = []
    for first in order:
        idx = first
        sample = ds._load_sample(ds.sample_paths[idx])
        while len(sample["motion"]) < ds.min_motion_length:
            if listed is None:
                sample = None
                break
            idx = (idx + 1) % len(names)
            sample = ds._load_sample(ds.sample_paths[idx])
        if sample is None:
            continue
        total, start = len(sample["motion"]), 0
        if total >= ds.max_motion_length:
            h = int(hashlib.sha1(_canonical_crop_key(ds.sample_paths[idx]).encode()).hexdigest()[:8], 16)
            start = int(np.random.default_rng(h).integers(0, total - ds.max_motion_length + 1))
        n = min(total, ds.max_motion_length)
        quat, pos = recover_root_rot_pos(torch.as_tensor(sample["motion"])[None])
        quat, pos = quat[0], pos[0]

        def to_window(xz):  # (k, 2) in the track frame -> window frame
            p3 = torch.zeros(len(xz), 3)
            p3[:, [0, 2]] = torch.as_tensor(xz, dtype=torch.float32) - pos[start, [0, 2]]
            return qrot(quat[start].expand(len(xz), 4), p3)[:, [0, 2]].numpy()

        ego_input = np.asarray(sample["ego"][start:start + n], dtype=np.float64)
        rows.append(dict(path=names[first], n=n, root=to_window(pos[start:start + n, [0, 2]]),
                         ego_window=to_window(ego_input), ego_input=ego_input))
    return rows


def inputs_of(rows):
    """Arrays over the rows: angle and distance in both frames, the stop of the recorded root path, and `seen`.

    seen is the number of window frames with a vehicle position. A window without one has no inputs (NaN in all
    four) and the caller decides what to do with it.
    """
    out = {f"{k}_{frame}": np.full(len(rows), np.nan) for k in ("angle", "distance") for frame in FRAMES}
    for i, r in enumerate(rows):
        for frame in FRAMES:
            ego = r[f"ego_{frame}"]
            assert np.isfinite(ego).all(), r["path"]
            if len(ego):
                out[f"angle_{frame}"][i], out[f"distance_{frame}"][i] = geometry_inputs(ego)
    out["stop"] = np.array([float(is_stopping(r["root"])) for r in rows])
    out["paths"] = np.array([r["path"] for r in rows])
    out["n"] = np.array([r["n"] for r in rows])
    out["seen"] = np.array([len(r["ego_window"]) for r in rows])
    return out


def keep_rows(x, keep):
    return {k: v[keep] for k, v in x.items()}


# ---------------------------------------------------------------- model A, logistic regression
def design(angle, distance, parts=("angle", "distance")):
    cols = [np.ones(len(angle))]
    if "angle" in parts:
        moves = np.isfinite(angle)
        cols += [np.where(moves, angle, 0.0) / 90.0, (~moves).astype(float)]
    if "distance" in parts:
        cols.append(np.log1p(distance))
    return np.stack(cols, axis=1)


def fit_logistic(x, y):
    def loss(b):
        z = x @ b
        return np.mean(np.logaddexp(0.0, z) - y * z), x.T @ (expit(z) - y) / len(y)

    res = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=5000, ftol=1e-12, gtol=1e-8))
    assert res.success, res.message
    return res.x


# ---------------------------------------------------------------- model B, table of stopping rates
def angle_class(angle):
    return np.where(np.isfinite(angle), np.digitize(angle, ANGLE_EDGES[1:-1]), ANGLE_CLASSES - 1)


def cell_of_table(angle, distance, edges):
    return angle_class(angle) * DISTANCE_CLASSES + np.digitize(distance, edges)


def fit_table(angle, distance, y, pseudo=PSEUDO):
    edges = np.quantile(distance, np.arange(1, DISTANCE_CLASSES) / DISTANCE_CLASSES)
    cell = cell_of_table(angle, distance, edges)
    base = y.mean()
    rate = [(y[cell == c].sum() + pseudo * base) / ((cell == c).sum() + pseudo) for c in range(ANGLE_CLASSES * DISTANCE_CLASSES)]
    return dict(edges=edges.tolist(), rate=[float(v) for v in rate])


# ---------------------------------------------------------------- fit and predict
def fit_all(train):
    y = train["stop"]
    assert all(np.isfinite(train[f"distance_{frame}"]).all() for frame in FRAMES), "windows without a vehicle position"
    fit = dict(n_train=int(len(y)), train_rate=float(y.mean()))
    for frame in FRAMES:
        a, d = train[f"angle_{frame}"], train[f"distance_{frame}"]
        fit[frame] = dict(table=fit_table(a, d, y),
                          logistic={name: fit_logistic(design(a, d, parts), y).tolist() for name, parts in PARTS.items()})
    return fit


def predict(fit, held, frame, model, parts="angle and distance"):
    a, d = held[f"angle_{frame}"], held[f"distance_{frame}"]
    if model == "table":
        t = fit[frame]["table"]
        return np.array(t["rate"])[cell_of_table(a, d, np.array(t["edges"]))]
    return expit(design(a, d, PARTS[parts]) @ np.array(fit[frame]["logistic"][parts]))


# ---------------------------------------------------------------- scores
def scores(q, stop):
    s = stop.astype(bool)
    return dict(ECS=ecs(q, s, ~s), AUC=auc(q, s, ~s) if q.std() > 0 else 0.5, Brier=float(((q - stop) ** 2).mean()), rate=float(q.mean()))


def roc_of(stop):
    def fn(r, idx):
        s = stop[idx].astype(bool)
        return auc(r["p"][idx], s, ~s)
    return fn


def neg_brier_of(stop):
    """Minus the Brier score, so that a positive contrast favors the first run. K samples: sampling noise removed."""
    def fn(r, idx):
        p = r["p"][idx]
        noise = (p * (1 - p)).mean() / (r["k"] - 1) if r["k"] > 1 else 0.0
        return -(((p - stop[idx]) ** 2).mean() - noise)
    return fn


def ecs_within(p, stop, cell, idx):
    """ECS inside the cells, weighted by cell size. Cells without a stopping or a walking condition carry no score."""
    s, parts = stop[idx].astype(bool), []
    for c in np.unique(cell[idx]):
        m = cell[idx] == c
        e = ecs(p[idx], s & m, ~s & m)
        if not np.isnan(e):
            parts.append((e, m.sum()))
    return sum(e * w for e, w in parts) / sum(w for _, w in parts) if parts else np.nan


def describe(tag, x):
    moves = np.isfinite(x["angle_window"])
    q = np.quantile(x["distance_window"], [0.25, 0.5, 0.75])
    return (f"{tag}: {len(x['stop'])} windows, stopping rate {x['stop'].mean():.3f}, vehicle hardly moves {1 - moves.mean():.1%}, "
            f"distance quartiles {q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f} m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["scene_val", "scene_test"])
    ap.add_argument("--selection", default="research/data/resplit_selection.json")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent.parent / "data"))
    args = ap.parse_args()
    split, data = args.split, Path(args.data)  # build_cfg overwrites sys.argv
    fit_file = data / FIT_FILE
    if split == "scene_test":
        assert fit_file.exists(), "run --split scene_val first: the test run fits nothing"

    cells, ref = load_cells(data, pick(json.load(open(args.selection)), "rs1"), split)
    stop, paths, lens, gt = ref["stop"], ref["paths"], ref["lens"], ref["gt"]
    runs = {name: cells[cell] for name, cell in CELLS.items()}

    from regressor_baseline import SCENE, build_cfg, get_loaders
    dm = get_loaders(build_cfg(SCENE, scene=True, test_split=split.removeprefix("scene_")))
    rows = read_windows(dm.test_dataset, listed=paths)
    # The reading above against the dumps and against the function the paper's angle analysis uses.
    assert [r["n"] for r in rows] == list(lens)
    assert max(np.abs(r["root"] - gt[i, :r["n"]]).max() for i, r in enumerate(rows)) < 0.02
    ego_ref = load_geometry(split, paths, lens, gt, dataset=dm.test_dataset)[0]
    assert max(np.abs(r["ego_window"] - e).max() for r, e in zip(rows, ego_ref)) < 1e-4
    held = inputs_of(rows)
    assert (held["seen"] > 0).all(), "a held-out window without a vehicle position cannot be scored"
    differ = int((held["stop"] != stop).sum())  # root path of the features against the decoded one of the dumps
    held["stop"] = stop

    if split == "scene_val":
        train = inputs_of(read_windows(dm.train_dataset))
        empty = int((train["seen"] == 0).sum())  # no vehicle position inside the window: no inputs, left out
        train = keep_rows(train, train["seen"] > 0)
        assert not set(train["paths"]) & set(held["paths"])
        assert not {scene_key(q) for q in train["paths"]} & {scene_key(q) for q in held["paths"]}, "a scene is on both sides"
        fit = fit_all(train)
        fit["train"] = describe("training partition", train) + f", windows without a vehicle position left out: {empty}"
        fit["written_by"] = dict(split=split, selection=args.selection,
                                 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        brier = {m: scores(predict(fit, held, "window", m), stop)["Brier"] for m in ("logistic", "table")}
        fit["selected"] = min(brier, key=brier.get)
        fit["validation_brier"] = brier
        json.dump(fit, open(fit_file, "w"), indent=1)
    fit = json.load(open(fit_file))
    chosen = fit["selected"]

    boot = Bootstrap(paths)
    n = len(stop)
    print(f"split={split} N={n} scenes={len(boot.clusters)} stopping rate={stop.mean():.3f}; seeds: "
          + ", ".join(f"{k} {len(v)}" for k, v in runs.items()))
    print(f"fit on the {fit['train']}")
    print(describe(f"this partition ({split})", held) + f"; stop labels that differ from the dumps: {differ}")
    print(f"baseline selected on validation: {chosen} (validation Brier logistic {fit['validation_brier']['logistic']:.4f}, "
          f"table {fit['validation_brier']['table']:.4f})")
    b = fit["window"]["logistic"]["angle and distance"]
    print(f"model A, window frame: logit p = {b[0]:+.3f} {b[1]:+.3f} angle/90 {b[2]:+.3f} [hardly moves] {b[3]:+.3f} log(1 + distance)")
    print("* = 95% scene-bootstrap interval excludes 0 and all seed pairs agree in sign")

    print(f"\n   {'predictor of stopping':46s}{'ECS':>8s}{'AUC':>7s}{'Brier':>8s}{'stop rate':>11s}")
    for name, rs in runs.items():
        every = np.arange(n)
        print(f"   {name + ' samples (mean of seeds)':46s}{np.mean([ecs(r['p'], stop == 1, stop == 0) for r in rs]):+8.3f}"
              f"{np.mean([roc_of(stop)(r, every) for r in rs]):7.3f}{-np.mean([neg_brier_of(stop)(r, every) for r in rs]):8.3f}"
              f"{np.mean([r['p'].mean() for r in rs]):11.3f}")
    table = [("A logistic, angle and distance", "window", "logistic", "angle and distance"),
             ("B table, angle and distance", "window", "table", None),
             ("A logistic, angle alone", "window", "logistic", "angle alone"),
             ("A logistic, distance alone", "window", "logistic", "distance alone"),
             ("A logistic, both, input frame", "input", "logistic", "angle and distance"),
             ("B table, both, input frame", "input", "table", None)]
    for label, frame, model, parts in table:
        s = scores(predict(fit, held, frame, model, parts or "angle and distance"), stop)
        mark = "  <- baseline" if (frame, model, parts or "angle and distance") == ("window", chosen, "angle and distance") else ""
        print(f"   {label:46s}{s['ECS']:+8.3f}{s['AUC']:7.3f}{s['Brier']:8.3f}{s['rate']:11.3f}{mark}")
    print(f"   {'constant training rate':46s}{0:+8.3f}{0.5:7.3f}{((fit['train_rate'] - stop) ** 2).mean():8.3f}{fit['train_rate']:11.3f}")
    print("   Brier of the samples has the sampling noise of the K draws removed, as in the paper.")

    base = dict(p=predict(fit, held, "window", chosen), k=1)
    print(f"\nContrasts with the baseline ({chosen}), positive favors the model")
    for name in ("EgoPed", "Full-seq", "prior"):
        print(f"   {name:9s} ROC area {fmt(boot.contrast(roc_of(stop), runs[name], [base]))}   "
              f"Brier {fmt(boot.contrast(neg_brier_of(stop), runs[name], [base]))}")

    t = fit["window"]["table"]
    cell = cell_of_table(held["angle_window"], held["distance_window"], np.array(t["edges"]))
    print(f"\nECS within the {ANGLE_CLASSES * DISTANCE_CLASSES} cells of the table (distance classes at "
          + ", ".join(f"{e:.1f}" for e in t["edges"]) + " m), weighted by cell size")
    every = np.arange(n)
    for name in ("EgoPed", "Full-seq", "prior"):
        p = np.mean([r["p"] for r in runs[name]], axis=0)
        low, high = boot.ci(lambda idx: ecs_within(p, stop, cell, idx))
        print(f"   {name:9s} {ecs_within(p, stop, cell, every):+.3f} [{low:+.3f}, {high:+.3f}] (overall {ecs(p, stop == 1, stop == 0):+.3f})")
    print("   EgoPed minus prior within the cells: "
          + fmt(boot.contrast(lambda r, idx: ecs_within(r["p"], stop, cell, idx), runs["EgoPed"], runs["prior"])))


if __name__ == "__main__":
    main()
