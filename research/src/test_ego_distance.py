#!/usr/bin/env python3
"""Checks of the distance edit: direction and outcomes on made-up paths, the edited input on the validation data.

The second part needs the dataset (CPU, no model).
Usage: python research/src/test_ego_distance.py [--made-up]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ego_distance import STRIDE, change, crosses_in_front, first_crossing, metres_of, moved, scene_draws  # noqa: E402
from eval_ade_fde import AWAY_MIN_GAP, away_direction, distanced_egos, edited_egos, window_start  # noqa: E402


def test_direction():
    ego = np.array([[10.0, 0.0], [10.0, 1.0], [10.0, 2.0], [3.0, 4.0]])
    ped = np.array([[0.0, 0.0], [0.0, 0.5], [0.0, 1.0], [0.0, 0.0]])
    assert np.allclose(away_direction(ego, ped, 0), [1, 0])
    assert np.allclose(away_direction(ego, ped, 3), [0.6, 0.8])  # a later window start takes that frame
    assert np.allclose(away_direction(ego, ped, 1), np.array([10, 0.5]) / np.hypot(10, 0.5))
    assert away_direction(ego, ped, 4) is None  # the window starts past the end of the record
    assert away_direction(np.array([[0.3, 0.0]]), np.array([[0.0, 0.0]]), 0) is None  # too close for a direction
    assert away_direction(np.array([[0.3, 0.0]]), np.array([[0.0, 0.0]]), 0, min_gap=0.1) is not None
    u = away_direction(ego + [5, -7], ped + [5, -7], 0)
    assert np.allclose(u, [1, 0])  # only the line between the two counts, not where the frame has its origin
    print("direction: unit vector from pedestrian to vehicle at the window start, none below the minimum gap")


def test_moved():
    ego = np.array([[0.0, 8.0], [0.0, 6.0], [0.0, 4.0]])  # drives toward the pedestrian at the origin
    out = moved(ego, 5.0, AWAY_MIN_GAP)
    assert np.allclose(out, ego + [0, 5])
    assert np.allclose(np.diff(out, axis=0), np.diff(ego, axis=0))  # heading, speed and shape stay
    assert np.isclose(np.linalg.norm(out[0]), np.linalg.norm(ego[0]) + 5)
    near = np.array([[0.1, 0.0], [1.0, 0.0]])
    assert np.array_equal(moved(near, 5.0, AWAY_MIN_GAP), near)
    padded = np.vstack([ego, np.full((2, 2), np.nan)])  # a vehicle record that ends before the window does
    out = moved(padded, 5.0, AWAY_MIN_GAP)
    assert np.allclose(out[:3], ego + [0, 5]) and np.isnan(out[3:]).all()
    assert metres_of("d05") == 5.0 and metres_of("d20") == 20.0 and metres_of("t05") == -5.0
    from ego_distance import AWAY_PREFIX, BASE, PRIMARY
    from eval_ade_fde import AWAY_TEST_METRES

    names = ("t10", "t05", "t02", "d00", "d02", "d05", "d10", "d20")  # the test pass and its twin run
    assert sorted(metres_of(n) for n in names) == sorted(AWAY_TEST_METRES)
    assert BASE["scene_test"] == AWAY_PREFIX + "d00" and set(PRIMARY) <= set(names)
    assert np.allclose(moved(ego, -3.0, AWAY_MIN_GAP), ego - [0, 3])  # toward the pedestrian
    print("moved: the path in the window frame is translated along its first position")


def test_crossing():
    ped = np.stack([np.linspace(-4, 4, 40), np.zeros(40)], 1)  # walks along x through the origin at frame 20
    late = np.stack([np.zeros(40), np.linspace(-30, 2, 40)], 1)  # the vehicle reaches the origin near frame 37
    early = np.stack([np.zeros(40), np.linspace(-2, 30, 40)], 1)  # the vehicle is past the origin at frame 3
    assert crosses_in_front(ped, late)
    assert not crosses_in_front(ped, early)  # the paths intersect, but behind the vehicle
    assert not crosses_in_front(ped, late + [10, 0])  # no intersection
    stand = np.zeros((40, 2)) + [0.0, -3.0]
    assert not crosses_in_front(stand, late + [5, 0])
    assert first_crossing(ped, late) == (18, 36) and first_crossing(ped, early) == (18, 2)
    assert first_crossing(ped[:1], late) is None and first_crossing(stand, stand + [1, 0]) is None
    assert first_crossing(stand, stand) == (0, 0)  # the same place counts as touching, as in the labels

    # the same answer as the segment-by-segment test of the labels, on random walks and on paths that touch
    from intention_labels import _segments_intersect, paths_cross

    def slow(p, e):
        p, e = p[::STRIDE], e[::STRIDE]
        for i in range(len(p) - 1):
            for j in range(len(e) - 1):
                if _segments_intersect(p[i], p[i + 1], e[j], e[j + 1]):
                    return i * STRIDE, j * STRIDE
        return None

    rng = np.random.default_rng(1)
    found = 0
    for trial in range(300):
        a = np.cumsum(rng.normal(0, 0.3, (30, 2)), 0) + rng.normal(0, 2, 2)
        b = np.cumsum(rng.normal(0, 0.3, (40, 2)), 0) + rng.normal(0, 2, 2)
        if trial % 5 == 0:
            a[10:] = a[10]  # a pedestrian who stands
        if trial % 7 == 0:
            b = np.round(b)  # collinear and touching segments
            a = np.round(a)
        got = first_crossing(a, b)
        assert got == slow(a, b), trial
        assert (got is not None) == paths_cross(a, b, stride=STRIDE)
        found += got is not None
    assert 30 < found < 270, found  # both answers occur often enough to be compared
    print("crossing: in front means the vehicle reaches the place later, and all pairs at once give the labels' answer")


def test_change():
    rng = np.random.default_rng(0)
    n = 300
    paths = [f"nuscenes/train/{i // 3}_{i}.json" for i in range(n)]
    rows = np.arange(n)
    draws, scenes = scene_draws(paths, rows, 400)
    assert scenes == 100 and all(len(d) == n for d in draws)
    base = [dict(stop=rng.random((n, 5)) < 0.3) for _ in range(3)]
    same = change(base, base, "stop", rows, draws)
    assert same["change"] == 0 and not same["rule"]
    more = [dict(stop=b["stop"] | (rng.random((n, 5)) < 0.2)) for b in base]
    up = change(base, more, "stop", rows, draws)
    assert 0.08 < up["change"] < 0.2 and up["lo"] > 0 and up["rule"]
    assert np.isclose(up["edit"] - up["base"], up["change"])
    mixed = [more[0], base[1], dict(stop=base[2]["stop"] & (rng.random((n, 5)) < 0.5))]
    assert not change(base, mixed, "stop", rows, draws)["rule"]  # the seeds disagree in sign
    assert up["rule_pairs"] and len(up["pairs"]) == 9 and not same["rule_pairs"]
    # every seed gains a little, but less than the seeds differ from each other: three pairs agree, nine do not
    apart = [dict(stop=np.full((n, 5), level)) for level in (0.1, 0.3, 0.5)]
    slight = [dict(stop=a["stop"] + 0.05) for a in apart]
    gain = change(apart, slight, "stop", rows, draws)
    assert gain["rule"] and not gain["rule_pairs"] and min(gain["pairs"]) < 0 < max(gain["pairs"])
    part, _ = scene_draws(paths, rows[:30], 50)
    assert all(set(d) <= set(range(30)) for d in part)
    # a subset is addressed by the row numbers of the dump: what lies outside it must not enter
    wild = [dict(stop=np.where(np.arange(n)[:, None] < 30, m["stop"], 100.0)) for m in more]
    inside, whole = change(base, wild, "stop", rows[:30], part), change(base, more, "stop", rows[:30], part)
    assert inside == whole and abs(inside["change"]) < 1
    late_rows = rows[200:260]
    late_draws, _ = scene_draws(paths, late_rows, 50)
    assert all(set(d) <= set(late_rows) for d in late_draws)
    assert np.isclose(change(base, more, "stop", late_rows, late_draws)["base"], np.mean([b["stop"][late_rows].mean() for b in base]))
    print("change: paired change with scene bootstrap, the rule needs all seeds of one sign")


def test_failure_is_loud():
    """An edit that raises must stop the run. The loader itself would answer the exception with the next sample."""
    class Stub:
        sample_paths = ["a", "b"]

        def _load_sample(self, path):
            return dict(ego=np.zeros((3, 2), dtype="float32"), motion=np.zeros((3, 4)))

        def __len__(self):
            return 2

        def __getitem__(self, i):
            return dict(ego=self._load_sample(self.sample_paths[i])["ego"])

    ds = Stub()
    assert edited_egos(ds, lambda path, sample: sample["ego"] + 1).max() == 1

    def broken(path, sample):
        if path == "b":
            raise KeyError("ped_root_xz")
        return sample["ego"]

    try:
        edited_egos(ds, broken)
    except RuntimeError as e:
        assert "1 tracks" in str(e) and isinstance(e.__cause__, KeyError)
    else:
        raise AssertionError("a failing edit went unnoticed")
    assert "_load_sample" not in vars(ds)
    print("failure: an edit that raises stops the run")


def test_away():
    from teaser_generate import build

    _, datamodule, _ = build(dict(cfg="configs/config_ego_motion_new_vae_stoch.yaml", ckpt="unused", guidance=15), "scene_val")
    ds = datamodule.test_dataset
    raw = lambda e: e * (ds.ego_std + 1e-8) + ds.ego_mean
    n = len(ds)
    items = [ds[i] for i in range(n)]
    plain = np.stack([it["ego"] for it in items]).astype("float32")
    lens = [int(it["length"]) for it in items]
    assert np.array_equal(distanced_egos(ds, 0.0), plain)  # no move: the dataset's own input
    assert np.array_equal(edited_egos(ds, lambda path, sample: None), plain)
    assert "_load_sample" not in vars(ds)  # the loader of the class is back

    samples = [ds._load_sample(p) for p in ds.sample_paths]

    def shown(i):  # a track under the minimum length is answered with the next one
        while len(samples[i]["motion"]) < ds.min_motion_length:
            i = (i + 1) % n
        return i

    # the pedestrian position the edit uses is the root path the motion decodes to (load_geometry and the dumps)
    import torch
    from mld.data.humanml.scripts.motion_process import recover_root_rot_pos

    for s in samples[::25]:
        root = recover_root_rot_pos(torch.as_tensor(s["motion"])[None])[1][0][:, [0, 2]].numpy()
        m = min(len(root), len(s["ped_root_xz"]))
        assert np.abs(root[:m] - s["ped_root_xz"][:m]).max() < 1e-3

    windowed = 0
    for i in range(n):  # the window start of the edit is the one the loader cuts
        j = shown(i)
        s = samples[j]
        start = window_start(ds, ds.sample_paths[j], len(s["motion"]))
        windowed += start > 0
        m = min(lens[i], len(s["ego"]) - start)
        assert np.abs(raw(plain[i, :m]) - s["ego"][start:start + m]).max() < 2e-3, (ds.sample_paths[j], start)
    assert windowed > 0.2 * n

    for metres in (5.0, 20.0):
        out = distanced_egos(ds, metres)
        moved_rows = 0
        for i in range(n):
            j, L = shown(i), lens[i]
            s = samples[j]
            start = window_start(ds, ds.sample_paths[j], len(s["motion"]))
            assert np.array_equal(out[i, L:], plain[i, L:])  # padding untouched
            m = min(L, len(s["ego"]) - start)
            step = raw(out[i, :m]) - raw(plain[i, :m])
            gap = s["ego"][start] - s["ped_root_xz"][start]
            if np.linalg.norm(gap) < AWAY_MIN_GAP:
                assert np.array_equal(out[i, :L], plain[i, :L])
                continue
            assert np.abs(step - step[0]).max() < 4e-3, ds.sample_paths[j]  # one rigid translation
            assert np.allclose(step[0], metres * gap / np.linalg.norm(gap), atol=4e-3), ds.sample_paths[j]
            after = np.linalg.norm(raw(out[i, 0]) - s["ped_root_xz"][start])
            assert abs(after - np.linalg.norm(gap) - metres) < 4e-3  # exactly that much further at the window start
            moved_rows += 1
        assert moved_rows > 0.95 * n
        print(f"away {metres:g} m: {moved_rows} of {n} rows are translated rigidly and start exactly that much further")

    # in the window frame of the report the same edit is moved(): the path translated along its first position
    from coupling_breakdown import load_geometry
    from ego_distance import DATA

    dump = np.load(DATA / "ade_fde_rs1_pooled_s1234_ep1399_cfg15_rp_base_scene_val_k5.npz")
    pick = np.arange(0, n, 9)
    paths, dump_lens, gt = [str(p) for p in dump["paths"][pick]], dump["lengths"][pick], dump["roots_gt"][pick]
    before = load_geometry("scene_val", paths, dump_lens, gt, dataset=ds)[0]
    load = ds._load_sample

    def far(path):
        s = load(path)
        u = away_direction(s["ego"], s["ped_root_xz"], window_start(ds, path, len(s["motion"])))
        s["ego"] = s["ego"] + 5.0 * u
        return s

    ds._load_sample = far
    try:
        after = load_geometry("scene_val", paths, dump_lens, gt, dataset=ds)[0]
    finally:
        del ds._load_sample
    worst = max(np.abs(a - moved(b, 5.0, AWAY_MIN_GAP)).max() for a, b in zip(after, before))
    assert worst < 0.01, worst
    assert max(abs(np.linalg.norm(a[0]) - np.linalg.norm(b[0]) - 5.0) for a, b in zip(after, before)) < 0.01
    print(f"window frame: the edit of the input is the translation of the report on {len(pick)} rows, to {worst:.4f} m")

    # a mirrored copy gets the mirrored edit, where both show the same window of the track
    out = distanced_egos(ds, 5.0)
    key = lambda p: "/".join(Path(p).parts[-3:])
    index = {key(ds.sample_paths[shown(i)]): i for i in range(n)}
    start_of = lambda i: window_start(ds, ds.sample_paths[shown(i)], len(samples[shown(i)]["motion"]))
    gaps, other_window = [], []
    for k, i in index.items():
        source, folder, name = k.split("/")
        twin = index.get(f"{source}/{folder}/M{name}")
        if twin is None or lens[i] != lens[twin]:
            continue
        gap = np.abs(raw(out[i, :lens[i]]) * [-1, 1] - raw(out[twin, :lens[i]])).max()
        # a track longer than the window is cut at another place for the copy: the pedestrian stands elsewhere
        # at that start, so the direction of the edit differs even where the vehicle input happens to agree
        (gaps if start_of(i) == start_of(twin) else other_window).append(gap)
    gaps = np.array(gaps)
    assert len(gaps) > 150 and gaps.max() < 0.05, (len(gaps), gaps.max())
    print(f"mirror: {len(gaps)} pairs with the same window, edited inputs mirror each other to {gaps.max():.3f} m at most "
          f"({len(other_window)} pairs show different windows)")

if __name__ == "__main__":
    test_direction()
    test_moved()
    test_crossing()
    test_change()
    test_failure_is_loud()
    if "--made-up" not in sys.argv:
        test_away()
    print("ok")
