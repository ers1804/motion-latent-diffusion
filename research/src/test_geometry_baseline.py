#!/usr/bin/env python3
"""Known answers for geometry_baseline: no GPU, no data. Usage: python research/src/test_geometry_baseline.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry_baseline import (ANGLE_CLASSES, DISTANCE_CLASSES, angle_class, cell_of_table, design, ecs_within,  # noqa: E402
                               fit_all, fit_logistic, fit_table, geometry_inputs, inputs_of, keep_rows, neg_brier_of, predict,
                               read_windows, roc_of, scores)


class FakeDataset:
    """Tracks that walk along +z at v metres per frame, in the 263-dimensional layout (root velocity in 1:3)."""
    min_motion_length, max_motion_length = 40, 196

    def __init__(self, lengths, v=0.05):
        self.lengths, self.v = lengths, v
        self.sample_paths = [f"/data/nuscenes/train/{i}_1.json" for i in range(len(lengths))]

    def _load_sample(self, path):
        t = self.lengths[self.sample_paths.index(path)]
        motion = np.zeros((t, 263), dtype=np.float32)
        motion[:, 2] = self.v
        ego = np.stack([np.full(t, 3.0), np.arange(t) * 0.5 - 10.0], axis=1).astype(np.float32)  # passes at x = 3
        return dict(motion=motion, ego=ego)


def main():
    t = np.arange(196)
    # A vehicle that drives along the facing axis at x = 3: angle 0, distance 3.
    angle, dist = geometry_inputs(np.stack([np.full(196, 3.0), t * 0.5 - 10], axis=1))
    assert abs(angle) < 1e-6 and abs(dist - 3) < 1e-9, (angle, dist)
    # Across the facing axis, 4 m ahead: angle 90, distance 4.
    angle, dist = geometry_inputs(np.stack([t * 0.5 - 10, np.full(196, 4.0)], axis=1))
    assert abs(angle - 90) < 1e-6 and abs(dist - 4) < 1e-9, (angle, dist)
    # A vehicle that stands has no direction of travel.
    angle, dist = geometry_inputs(np.tile([3.0, 4.0], (196, 1)))
    assert np.isnan(angle) and abs(dist - 5) < 1e-9

    # Design: the angle term is zero and the flag is one when the angle is undefined.
    x = design(np.array([45.0, np.nan]), np.array([0.0, np.e - 1]))
    assert np.allclose(x, [[1, 0.5, 0, 0], [1, 0, 1, 1]])
    assert design(np.array([45.0]), np.array([1.0]), ("angle",)).shape == (1, 3)
    assert design(np.array([45.0]), np.array([1.0]), ("distance",)).shape == (1, 2)

    # Logistic regression recovers the coefficients that generated the labels.
    rng = np.random.default_rng(0)
    n = 200_000
    angle = np.where(rng.random(n) < 0.2, np.nan, rng.uniform(0, 90, n))
    dist = rng.uniform(0, 40, n)
    truth = np.array([-1.5, 2.0, 0.7, -0.3])
    x = design(angle, dist)
    y = (rng.random(n) < 1 / (1 + np.exp(-x @ truth))).astype(float)
    b = fit_logistic(x, y)
    assert np.abs(b - truth).max() < 0.06, b

    # Table: classes, cells and the shrunk rate of one cell.
    assert list(angle_class(np.array([0.0, 9.9, 10.0, 39.0, 60.0, 90.0, np.nan]))) == [0, 0, 1, 2, 4, 4, 5]
    a = np.array([5.0] * 8 + [70.0] * 8)
    d = np.array([1.0, 2.0, 3.0, 4.0] * 4)
    lab = np.array([1.0] * 4 + [0.0] * 12)
    tab = fit_table(a, d, lab, pseudo=2.0)
    assert len(tab["rate"]) == ANGLE_CLASSES * DISTANCE_CLASSES and np.allclose(tab["edges"], [1.75, 2.5, 3.25])
    cell = cell_of_table(a, d, np.array(tab["edges"]))
    assert list(cell[:4]) == [0, 1, 2, 3] and list(cell[8:12]) == [16, 17, 18, 19]
    # Cell 0 holds rows 0 and 4, one stop of two, base rate 0.25: (1 + 2 * 0.25) / (2 + 2).
    assert abs(tab["rate"][0] - 1.5 / 4) < 1e-12
    assert abs(tab["rate"][23] - 0.25) < 1e-12  # an empty cell states the base rate

    # fit_all and predict agree with the parts above, in both frames.
    train = {"stop": y[:5000]}
    for frame in ("window", "input"):
        train[f"angle_{frame}"], train[f"distance_{frame}"] = angle[:5000], dist[:5000]
    fit = fit_all(train)
    q = predict(fit, train, "window", "logistic")
    assert np.allclose(q, 1 / (1 + np.exp(-design(angle[:5000], dist[:5000]) @ np.array(fit["window"]["logistic"]["angle and distance"]))))
    assert abs(q.mean() - y[:5000].mean()) < 1e-4  # maximum likelihood with an intercept reproduces the rate
    q = predict(fit, train, "input", "table")
    assert q.min() >= 0 and q.max() <= 1 and abs(q.mean() - y[:5000].mean()) < 0.01
    assert predict(fit, train, "window", "logistic", "angle alone").shape == (5000,)

    # Scores: a perfect statement, and the contrast functions.
    stop = (np.arange(100) % 2).astype(float)
    s = scores(stop.copy(), stop)
    assert s["ECS"] == 1 and s["AUC"] == 1 and s["Brier"] == 0
    assert scores(np.full(100, 0.3), stop)["AUC"] == 0.5
    every = np.arange(100)
    assert roc_of(stop)(dict(p=stop, k=1), every) == 1 and roc_of(stop)(dict(p=1 - stop, k=1), every) == 0
    # p = 0.4 from K=5 samples against half stops: raw 0.26, sampling noise 0.4 * 0.6 / 4 = 0.06.
    assert abs(neg_brier_of(stop)(dict(p=np.full(100, 0.4), k=5), every) + 0.20) < 1e-12
    assert abs(neg_brier_of(stop)(dict(p=np.full(100, 0.4), k=1), every) + 0.26) < 1e-12

    # ECS within cells: a statement that only knows the cell has no score inside the cells.
    cell = np.repeat([0, 1], 50)
    lab = np.concatenate([np.r_[np.ones(40), np.zeros(10)], np.r_[np.ones(10), np.zeros(40)]])
    by_cell = np.where(cell == 0, 0.8, 0.2)
    assert abs(ecs_within(by_cell, lab, cell, every)) < 1e-12 and by_cell[lab == 1].mean() - by_cell[lab == 0].mean() > 0.3
    assert abs(ecs_within(lab, lab, cell, every) - 1) < 1e-12
    one_sided = np.r_[np.ones(50), lab[50:]]  # cell 0 has no walking condition and is left out
    assert abs(ecs_within(one_sided, one_sided, cell, every) - 1) < 1e-12

    # Windows: a short track is whole, a long one is cut, and the window frame starts at the pedestrian.
    ds = FakeDataset([100, 300, 20, 60])
    rows = read_windows(ds)
    assert [r["path"] for r in rows] == ["nuscenes/train/0_1.json", "nuscenes/train/1_1.json", "nuscenes/train/3_1.json"]
    assert [r["n"] for r in rows] == [100, 196, 60]
    for r in rows:
        assert np.abs(r["root"][0]).max() < 1e-6 and abs(r["root"][-1, 1] - 0.05 * (r["n"] - 1)) < 1e-3
        assert np.abs(r["ego_window"][:, 0] - 3).max() < 1e-4  # the vehicle still passes 3 m to the side
    assert np.allclose(rows[0]["ego_window"], rows[0]["ego_input"], atol=1e-5)  # a window at the track start
    shift = rows[1]["ego_input"] - rows[1]["ego_window"]  # the long track: the frames differ by the walked way
    assert np.abs(shift - shift[0]).max() < 1e-4 and shift[0, 1] > 0
    start = round(float(shift[0, 1]) / 0.05)
    assert abs(rows[1]["ego_input"][0, 1] - (start * 0.5 - 10)) < 1e-4
    listed = read_windows(ds, listed=["nuscenes/train/2_1.json", "nuscenes/train/0_1.json"])
    assert [r["path"] for r in listed] == ["nuscenes/train/2_1.json", "nuscenes/train/0_1.json"]
    assert listed[0]["n"] == 60  # the row of the short track holds its neighbor, as the loader returns it
    x = inputs_of(rows)
    assert np.allclose(x["angle_window"], 0, atol=1e-4) and np.allclose(x["angle_input"], 0, atol=1e-4)
    assert np.allclose(x["distance_window"][[0, 2]], 3, atol=1e-3)  # these windows hold the moment of passing
    for frame, z0 in (("window", start * 0.5 - 10 - start * 0.05), ("input", start * 0.5 - 10)):
        expected = 3.0 if z0 <= 0 else float(np.hypot(3.0, z0))  # the long track: the vehicle may have passed already
        assert abs(x[f"distance_{frame}"][1] - expected) < 1e-3, (frame, start, x[f"distance_{frame}"][1], expected)
    assert list(x["stop"]) == [0, 0, 0] and list(x["n"]) == [100, 196, 60]
    still = FakeDataset([100], v=0.0)
    assert list(inputs_of(read_windows(still))["stop"]) == [1]  # a pedestrian who stands is a stop
    # A window without a vehicle position has no inputs, and the rows can be dropped together.
    rows[0]["ego_window"], rows[0]["ego_input"] = np.zeros((0, 2)), np.zeros((0, 2))
    x = inputs_of(rows)
    assert list(x["seen"]) == [0, 196, 60] and np.isnan(x["distance_window"][0]) and np.isnan(x["angle_input"][0])
    kept = keep_rows(x, x["seen"] > 0)
    assert list(kept["n"]) == [196, 60] and np.isfinite(kept["distance_window"]).all()
    assert np.isnan(ecs_within(lab, lab, cell, np.arange(0)))  # no cell with both kinds of condition

    # ROC area with ties: half of the pairs tied counts one half each, and a table predictor is all ties within a cell.
    tied = np.r_[np.full(50, 0.5), np.full(50, 0.5)]
    assert roc_of(stop)(dict(p=tied, k=1), every) == 0.5
    half = np.where(stop == 1, np.where(every < 50, 1.0, 0.5), 0.5)  # half of the stops ranked above everything
    assert abs(roc_of(stop)(dict(p=half, k=1), every) - 0.75) < 1e-12
    # The table and the single-input fits against an independent computation.
    tab = fit["input"]["table"]
    c = cell_of_table(train["angle_input"], train["distance_input"], np.array(tab["edges"]))
    assert np.allclose(predict(fit, train, "input", "table"), np.array(tab["rate"])[c])
    one = predict(fit, train, "window", "logistic", "distance alone")
    assert np.allclose(one, 1 / (1 + np.exp(-design(angle[:5000], dist[:5000], ("distance",)) @ np.array(fit["window"]["logistic"]["distance alone"]))))
    print("geometry_baseline: all checks passed")


if __name__ == "__main__":
    main()
