#!/usr/bin/env python3
"""Evaluator-independent conditioning metric: root-trajectory ADE/FDE (item 5).

For each evaluation sample, generate K motions conditioned on the ego
trajectory, recover the pedestrian root (pelvis) trajectory on the ground
plane (XZ) via feats2joints (denorm + recover_from_ric), and compare with the
ground-truth root trajectory over the true sequence length:

  ADE  = mean_t || root_gen(t) - root_gt(t) ||_2   (average displacement error)
  FDE  = || root_gen(L-1) - root_gt(L-1) ||_2      (final displacement error)
  minADE_K / minFDE_K = best of K samples per condition (standard for
  stochastic models), then averaged over the dataset.

Unlike R-Precision, this uses NO learned evaluator and NO model-specific
embedding space, so it is directly comparable across architectures.

Usage:
  python research/src/eval_ade_fde.py --model h4 [--k 5] [--split val_test]
  python research/src/eval_ade_fde.py --model rs1_egoped --cfg <yaml> --ckpt <ckpt> --guidance 10 --split scene_test
  EGOPED_MUNICH=<dir> python research/src/eval_ade_fde.py ... --split munich --save-roots   (munich_eval.py;
  munich_motion is the same set with the pedestrian's heading taken from its motion)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

NAS = os.environ.get("EGOPED_NAS", "/home/erik/NAS/methods/diffusion_gen")  # $TMPDIR/.. on the cluster
HM = os.environ.get("EGOPED_MODELS", f"{NAS}/models/helma_models/models/mld")
VT = "research/data/heldout_split/val_test"
FV = f"{NAS}/data/vae/mean_std_txt/ava_nuscenes_waymo"
SCENE = "research/data/scene_split_v1"  # scene-disjoint split: select on val, report on test
# External root-only test set of the labelled Munich drives, written there by munich_eval.py --materialize.
MUNICH = os.environ.get("EGOPED_MUNICH", "/tmp/egoped_munich")
FPS = 20
AWAY_MIN_GAP = 0.5  # metres between vehicle and pedestrian below which the line between them gives no direction
AWAY_TEST_METRES = (-10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0, 20.0)  # the one test pass of --ego-away, 0 is the twin run

MODELS = {
    "h4": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
               ckpt=f"{HM}/ego_motion_diffusion_h4_trans_dec/checkpoints/epoch=3399.ckpt",
               guidance=10),
    "h2": dict(cfg="configs/config_ego_motion_new_vae_stoch.yaml",
               ckpt=f"{HM}/ego_motion_diffusion_interaction_crop_weighted_1_helma/checkpoints/epoch=4399.ckpt",
               guidance=5),
    "h2_nopipe": dict(cfg="configs/config_ego_motion_new_vae_stoch.yaml",
                      ckpt=f"{HM}/ego_motion_diffusion_h2_nopipeline/checkpoints/epoch=1199.ckpt",
                      guidance=5),
    "h2_seedB": dict(cfg="configs/config_ego_motion_new_vae_stoch.yaml",
                     ckpt=f"{HM}/ego_motion_diffusion_h2_seedB/checkpoints/epoch=99.ckpt",
                     guidance=5),
    "h2_seedC": dict(cfg="configs/config_ego_motion_new_vae_stoch.yaml",
                     ckpt=f"{HM}/ego_motion_diffusion_h2_seedC/checkpoints/epoch=99.ckpt",
                     guidance=5),
    "h6": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_h6_unfreeze_ego.yaml",
               ckpt=f"{HM}/ego_motion_diffusion_h6_unfreeze_ego/checkpoints/epoch=3399.ckpt",
               guidance=10),
    "h4_uncond": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
                      ckpt=f"{HM}/ego_motion_diffusion_h4_trans_dec/checkpoints/epoch=3399.ckpt",
                      guidance=10, zero_ego=True),
    # --- information-ladder controls (2026-09-07): FID ranks marginals, so these
    # per-condition metrics are what decides the ladder.
    "ia": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
               ckpt=f"{HM}/ego_motion_diffusion_h4_pipeline/checkpoints/epoch=1299.ckpt",
               guidance=10),          # EgoPed-IA flagship (trained with interaction sampling)
    "ia_ep3399": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
                      ckpt=f"{HM}/ego_motion_diffusion_h4_pipeline/checkpoints/epoch=3399.ckpt",
                      guidance=10),   # epoch-matched to H4: separates under-training from the pipeline effect
    # fair rung: vehicle-only captions (5.17 bits). Best grid cell + epoch-matched cell.
    "text_fair": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
                      ckpt=f"{HM}/ego_motion_diffusion_text_egoonly/checkpoints/epoch=99.ckpt",
                      guidance=5,
                      extra=["model.condition=text", "model.denoiser.params.text_encoded_dim=768",
                             "DATASET.EGOMOTION.CAPTIONS_PATH=research/data/synth_captions.json",
                             "DATASET.EGOMOTION.CAPTION_VOCAB=egoonly"]),
    "text_fair_ep3399": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
                             ckpt=f"{HM}/ego_motion_diffusion_text_egoonly/checkpoints/epoch=3399.ckpt",
                             guidance=10,
                             extra=["model.condition=text", "model.denoiser.params.text_encoded_dim=768",
                                    "DATASET.EGOMOTION.CAPTIONS_PATH=research/data/synth_captions.json",
                                    "DATASET.EGOMOTION.CAPTION_VOCAB=egoonly"]),
    "uncond_trained": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
                           ckpt=f"{HM}/ego_motion_diffusion_uncond_trained/checkpoints/epoch=4999.ckpt",
                           guidance=1, zero_ego=True),
    # EgoPed-IA second seed (2345). Same recipe, same selection rule as seed 1
    # (best training-time val FID among saved checkpoints) -> epoch 899, not 1299.
    "ia_seed2": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
                     ckpt=f"{HM}/ego_motion_diffusion_h4_pipeline_seed2/checkpoints/epoch=899.ckpt",
                     guidance=10),
    "ia_seed2_ep1299": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
                            ckpt=f"{HM}/ego_motion_diffusion_h4_pipeline_seed2/checkpoints/epoch=1299.ckpt",
                            guidance=10),   # epoch-matched to seed 1's flagship
    # H4 seed variance: do the per-condition conclusions hold across seeds?
    "h4_seedB": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
                     ckpt=f"{HM}/ego_motion_diffusion_h4_seedB/checkpoints/epoch=3099.ckpt",
                     guidance=10),
    "h4_seedC": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
                     ckpt=f"{HM}/ego_motion_diffusion_h4_seedC/checkpoints/epoch=1799.ckpt",
                     guidance=10),
    # prior trained WITH the interaction pipeline: bounds EgoPed-IA's FID the way
    # uncond_trained (3.241) bounds H4 (3.392). ep4499 = best of the 3 late checkpoints.
    "uncond_pipeline": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
                            ckpt=f"{HM}/ego_motion_diffusion_uncond_pipeline/checkpoints/epoch=4499.ckpt",
                            guidance=1, zero_ego=True),
    "text_oracle": dict(cfg="configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml",
                        ckpt=f"{HM}/ego_motion_diffusion_text_ego/checkpoints/epoch=3099.ckpt",
                        guidance=10,
                        extra=["model.condition=text", "model.denoiser.params.text_encoded_dim=768",
                               "DATASET.EGOMOTION.CAPTIONS_PATH=research/data/synth_captions.json",
                               "DATASET.EGOMOTION.CAPTION_VOCAB=ego"]),
}


def body_stats(joints):
    """(foot-skate ratio, planted fraction, articulation) of one joint sequence (L, 22, 3).

    Skate ratio and planted fraction as in pose_quality_audit.py: the slowest foot joint over root speed while the
    person walks (0 = clean footfalls, 1 = rigid sliding), and the share of walking frames with a planted foot.
    Articulation: standard deviation over time of the root-relative joint positions, averaged over joints.
    """
    from pose_quality_audit import FEET, MOVING, PLANTED

    v = np.diff(joints, axis=0) * FPS
    root = np.linalg.norm(v[:, 0][:, [0, 2]], axis=-1)
    foot = np.linalg.norm(v[:, FEET][:, :, [0, 2]], axis=-1).min(1)
    walking = root > MOVING
    articulation = float((joints - joints[:, :1])[:, 1:].std(0).mean())
    if walking.sum() < 10:
        return np.nan, np.nan, articulation
    return float(np.median(foot[walking] / (root[walking] + 1e-8))), float((foot[walking] < PLANTED).mean()), articulation


def edited_egos(dataset, edit):
    """(rows, max length, 2) ego input of every row after edit(path, sample) -> new stored ego track, or None.

    The stored track is edited in metres before normalisation and cropping, so window, length and padding of a
    row are those of the unedited row. A row whose track is under the minimum length shows the next track, and
    the edit is that of the track shown.
    """
    load, failed = dataset._load_sample, []

    def loaded(path):
        sample = load(path)
        try:
            ego = edit(path, sample)
        except Exception as e:  # __getitem__ would answer an exception with the next sample, without a word
            failed.append((path, e))
            return sample
        if ego is not None:
            sample["ego"] = np.asarray(ego).astype(sample["ego"].dtype)
        return sample

    dataset._load_sample = loaded
    try:
        egos = np.stack([dataset[i]["ego"] for i in range(len(dataset))]).astype("float32")
    finally:
        del dataset._load_sample  # back to the method of the class
    if failed:
        raise RuntimeError(f"the edit failed for {len(failed)} tracks, e.g. {failed[0][0]}") from failed[0][1]
    return egos


def window_start(dataset, path, total):
    """First frame of the window an evaluation row shows of a track with `total` frames (deterministic crop)."""
    import hashlib

    from mld.data.EgoMotion import _canonical_crop_key

    if total < dataset.max_motion_length:
        return 0
    h = int(hashlib.sha1(_canonical_crop_key(path).encode()).hexdigest()[:8], 16)
    return int(np.random.default_rng(h).integers(0, total - dataset.max_motion_length + 1))


def away_direction(ego, ped, start, min_gap=AWAY_MIN_GAP):
    """Unit vector from the pedestrian to the vehicle at frame `start`, or None if they are closer than min_gap."""
    if start >= min(len(ego), len(ped)):
        return None
    gap = np.asarray(ego[start], dtype=float) - np.asarray(ped[start], dtype=float)
    dist = float(np.linalg.norm(gap))
    return gap / dist if dist >= min_gap else None


def distanced_egos(dataset, metres):
    """(rows, max length, 2) ego input of every row, the vehicle `metres` further from the pedestrian.

    The whole stored path is moved rigidly along the line from the pedestrian to the vehicle at the first frame
    of the window. At that frame the vehicle is `metres` further away on the same bearing, and its heading, speed
    and path shape are those of the recording. Vehicle and pedestrian share the frame of the stored track, so the
    direction holds for a window that starts later in the track as well.
    """
    if not getattr(dataset, "deterministic_crop", False) or getattr(dataset, "interaction_crop", False):
        raise ValueError("the distance edit needs the deterministic crop, the window start is hashed from the path")
    shown, still = set(), set()

    def distanced(path, sample):
        if len(sample["motion"]) < dataset.min_motion_length:
            return None  # never shown, its row gets the next track
        shown.add(path)
        start = window_start(dataset, path, len(sample["motion"]))
        u = away_direction(sample["ego"], sample["ped_root_xz"], start)
        if u is None:
            still.add(path)
            return None
        return sample["ego"] + metres * u

    egos = edited_egos(dataset, distanced)
    print(f"ego away {metres:+.2f} m: {len(shown) - len(still)} of the {len(shown)} tracks shown move, {len(still)} "
          f"have the vehicle within {AWAY_MIN_GAP} m of the pedestrian at the window start")
    return egos


def shifted_egos(dataset, table, metres, sources):
    """(rows, max length, 2) ego input of every row, with the tracked point of the vehicle moved along its heading.

    table: headings of ego_reference_point.py, unit vectors per frame of the stored track. Only tracks of `sources`
    move. The stored track is edited in metres before normalisation and cropping, so window, length and padding
    of a row are those of the unedited row. A track without a heading stays as it is and is counted.
    """
    from ego_reference_point import load_headings

    heading = load_headings(table)
    own = [p for p in dataset.sample_paths if Path(p).parts[-3] in sources]
    key = lambda p: "/".join(Path(p).parts[-3:])
    missing = [key(p) for p in own if key(p) not in heading]
    if missing:  # checked here: an exception inside __getitem__ would be answered with the next sample
        raise KeyError(f"{len(missing)} tracks are not in {table}, e.g. {missing[:3]}")
    problems = []

    def shifted(path, sample):
        h = heading.get(key(path)) if Path(path).parts[-3] in sources else None
        if h is not None and len(h) != len(sample["ego"]):
            problems.append(key(path))
        elif h is not None:
            return sample["ego"] + metres * h

    egos = edited_egos(dataset, shifted)
    if problems:
        raise ValueError(f"heading and stored track differ in length for {sorted(set(problems))[:3]}")
    without = sum(heading[key(p)] is None for p in own)
    print(f"ego shift {metres:+.2f} m for {sorted(sources)}: {len(own) - without} of {len(dataset.sample_paths)} tracks "
          f"move, {without} have no heading")
    return egos


def ego_editor(args, dataset):
    """f(ego, first row of the batch, ego lengths) -> the edited ego input of the two ego controls.

    --ego-swap: every row gets the ego input of a row from another scene, of the closest length (wrong vehicle).
    --ego-horizon S: the model sees the first S seconds of the ego trajectory; later frames continue at the
    velocity of the last 0.5 s (S=0: the vehicle stands at its start). Edited in metres, then normalised again.
    --ego-brake A (with --ego-horizon S > 0): after S seconds the vehicle keeps that direction but brakes at
    A m/s^2 until it stands. Against the same horizon without braking, only the speed profile differs.
    --ego-shift D: the tracked point of the vehicle lies D metres further ahead along its heading (shifted_egos).
    --ego-away D: the vehicle is D metres further from the pedestrian at the start of the window (distanced_egos).
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_scene_split import scene_of

    if getattr(args, "ego_shift", None) is not None or getattr(args, "ego_away", None) is not None:
        if getattr(args, "ego_away", None) is not None:
            egos = distanced_egos(dataset, args.ego_away)
        else:
            egos = shifted_egos(dataset, args.ego_headings, args.ego_shift, args.ego_shift_source)
        return lambda ego, start, ego_len: torch.as_tensor(egos[start:start + len(ego)], device=ego.device)

    items = [dataset[i] for i in range(len(dataset))]
    if args.ego_swap:
        egos = np.stack([it["ego"] for it in items]).astype("float32")
        lens = np.array([it["length"] for it in items])
        letter = {"ava": "A", "nuscenes": "N", "waymo": "W", "munich": "U"}
        scenes = [scene_of(letter[Path(p).parts[-3]] + Path(p).stem) for p in dataset.sample_paths]
        rng = np.random.default_rng(0)
        donor = np.empty(len(items), dtype=int)
        for i in range(len(items)):
            other = np.array([j for j in range(len(items)) if scenes[j] != scenes[i]])
            gap = np.abs(lens[other] - lens[i])
            donor[i] = rng.choice(other[gap == gap.min()])
        return lambda ego, start, ego_len: torch.as_tensor(egos[donor[start:start + len(ego)]], device=ego.device)

    cut = int(round(args.ego_horizon * FPS))
    brake = getattr(args, "ego_brake", None)

    def to_raw(e):
        if dataset.ego_mean is not None and dataset.ego_std is not None:
            return e * (dataset.ego_std + 1e-8) + dataset.ego_mean
        return e * dataset.ego_scale

    def edit(ego, start, ego_len):
        out = ego.detach().cpu().numpy().copy()
        for b, L in enumerate(ego_len):
            L = int(L)
            if cut >= L:
                continue
            raw = to_raw(out[b, :L])
            if cut == 0:
                raw[:] = raw[0]
            else:
                first = max(cut - 1 - FPS // 2, 0)
                v = (raw[cut - 1] - raw[first]) / max(cut - 1 - first, 1)
                steps = np.arange(1, L - cut + 1)
                if brake is None:
                    raw[cut:] = raw[cut - 1] + v * steps[:, None]
                else:
                    speed, t = np.linalg.norm(v) * FPS, steps / FPS  # m/s, s
                    travelled = np.where(t < speed / brake, speed * t - 0.5 * brake * t ** 2, speed ** 2 / (2 * brake))
                    raw[cut:] = raw[cut - 1] + v / max(np.linalg.norm(v), 1e-8) * travelled[:, None]
            out[b, :L] = dataset._normalize_ego(raw)
        return torch.as_tensor(out, device=ego.device)
    return edit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key of MODELS, or a free name with --cfg/--ckpt")
    ap.add_argument("--cfg", help="ad-hoc model: config")
    ap.add_argument("--ckpt", help="ad-hoc model: checkpoint")
    ap.add_argument("--guidance", type=float, default=10)
    ap.add_argument("--zero-ego", action="store_true")
    ap.add_argument("--ego-swap", action="store_true", help="wrong-vehicle control, see ego_editor")
    ap.add_argument("--ego-horizon", type=float, help="seconds of ego trajectory shown, see ego_editor")
    ap.add_argument("--ego-brake", type=float, help="m/s^2 of braking after the horizon, see ego_editor")
    ap.add_argument("--ego-shift", type=float, help="metres the tracked point of the vehicle moves ahead, see ego_editor")
    ap.add_argument("--ego-shift-source", nargs="+", default=["nuscenes"], choices=["nuscenes", "waymo"],
                    help="sources whose tracks move")
    ap.add_argument("--ego-headings", default="research/data/ego_heading_scene_val.npz")
    ap.add_argument("--ego-away", type=float,
                    help="metres the vehicle is moved away from the pedestrian (negative: toward), see ego_editor")
    ap.add_argument("--window-frame", action="store_true",
                    help="ego of a windowed track in the frame of the window start, for models trained that way (rs2_*)")
    ap.add_argument("--save-skate", action="store_true",
                    help="also save foot-skate ratio and articulation of every generated sample and of the labels")
    ap.add_argument("--k", type=int, default=5, help="samples per condition")
    ap.add_argument("--split", default="val_test", choices=["val_test", "full_val", "scene_val", "scene_test", "munich", "munich_motion"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--save-roots", action="store_true",
                    help="also save generated/GT root XZ trajectories (item 9 behavioral probe)")
    args = ap.parse_args()
    if args.ego_brake is not None and not args.ego_horizon:
        ap.error("--ego-brake needs --ego-horizon > 0")
    if args.ego_shift is not None and args.split != "scene_val":
        ap.error("--ego-shift is a check on validation, its headings exist for scene_val only")
    if args.ego_shift is not None and (args.zero_ego or MODELS.get(args.model, {}).get("zero_ego")):
        ap.error("--ego-shift would hand the shifted ego to a model that is evaluated without one")
    if args.ego_away is not None and args.split not in ("scene_val", "scene_test"):
        ap.error("--ego-away is defined on scene_val and applied once on scene_test (ego_distance.py)")
    if args.ego_away is not None and args.split == "scene_test" and args.ego_away not in AWAY_TEST_METRES:
        ap.error(f"the test pass of --ego-away is fixed to {sorted(AWAY_TEST_METRES)} m (ego_distance.py)")
    if args.ego_away is not None and (args.zero_ego or MODELS.get(args.model, {}).get("zero_ego")):
        ap.error("--ego-away would hand the edited ego to a model that is evaluated without one")
    if sum(x is not None and x is not False for x in (args.ego_shift, args.ego_away, args.ego_horizon, args.ego_swap or None)) > 1:
        ap.error("one ego edit at a time")
    if args.ckpt:
        spec = dict(cfg=args.cfg, ckpt=args.ckpt, guidance=args.guidance, zero_ego=args.zero_ego)
    else:
        spec = MODELS[args.model]
    munich = {"munich": f"{MUNICH}/label", "munich_motion": f"{MUNICH}/motion"}.get(args.split)  # heading variant
    scene = args.split.startswith("scene_") or bool(munich)  # exact resolution of the listed names
    split_dir = f"{munich}/split" if munich else SCENE if scene else (VT if args.split == "val_test" else FV)
    roots = (f"[{munich}/data/diffusion/munich]" if munich else
             f"[{NAS}/data/diffusion/ava, {NAS}/data/diffusion/nuscenes, {NAS}/data/diffusion/waymo]")

    overrides = [
        f"DATASET.EGOMOTION.ROOT={roots}",
        f"DATASET.EGOMOTION.MEAN_STD_PATH={split_dir}",
        f"DATASET.EGOMOTION.EGO_MEAN_STD_PATH={split_dir}",
        "DATASET.EGOMOTION.INTERACTION_CROP=False",
        "DATASET.EGOMOTION.INTERACTION_WEIGHTED_SAMPLING=False",
        # every model must see the identical 196-frame window per condition, otherwise the
        # paired comparison across models is meaningless (see EgoMotion.deterministic_crop)
        "DATASET.EGOMOTION.DETERMINISTIC_CROP=True",
        f"TEST.CHECKPOINTS={spec['ckpt']}",
        "METRIC.TYPE=['EgoMotionMetrics']",
        "TEST.REPLICATION_TIMES=1",
        f"TEST.SPLIT={'test' if args.split == 'scene_test' else 'val'}",
        f"model.guidance_scale={spec['guidance']}",
        f"TEST.BATCH_SIZE={args.batch}",
    ]
    if scene:
        overrides.append("DATASET.EGOMOTION.SCENE_SPLIT=True")
    if args.window_frame:
        overrides.append("DATASET.EGOMOTION.EGO_WINDOW_FRAME=True")
    overrides += spec.get("extra", [])
    sys.argv = ["eval_ade_fde", "--cfg", spec["cfg"], "--nodebug", "--overrides"] + overrides

    from mld.config import parse_args
    from mld.data.get_data import get_datasets
    from mld.models.get_model import get_model
    import pytorch_lightning as pl

    cfg = parse_args(phase="test")
    cfg.FOLDER = "results"
    pl.seed_everything(cfg.SEED_VALUE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    datasets = get_datasets(cfg, logger=None, phase="test")
    datamodule = datasets[0]
    model = get_model(cfg, datamodule)
    state = torch.load(spec["ckpt"], map_location="cpu")["state_dict"]
    model.load_state_dict(state)
    model = model.to(device).eval()

    datamodule.setup(stage="test")
    loader = datamodule.test_dataloader()
    edited = args.ego_swap or args.ego_horizon is not None or args.ego_shift is not None or args.ego_away is not None
    edit = ego_editor(args, datamodule.test_dataset) if edited else None

    ade_all, fde_all = [], []           # per condition, per k
    roots_gen, roots_gt, lens_all = [], [], []   # optional dumps (--save-roots)
    body_gen, body_gt = [], []                   # optional body statistics (--save-skate)
    n_cond = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            lengths = batch["length"]
            if spec.get("zero_ego"):
                batch["ego"] = torch.zeros_like(batch["ego"])
            if edit is not None:
                batch["ego"] = edit(batch["ego"], n_cond, batch["ego_length"])
            # GT root trajectory (denorm via datamodule.feats2joints)
            joints_ref = datamodule.feats2joints(batch["motion"].detach().cpu())
            gt_root = joints_ref[:, :, 0, [0, 2]].numpy()  # (B, T, 2)
            B = gt_root.shape[0]
            ades = np.zeros((B, args.k)); fdes = np.zeros((B, args.k))
            batch_gen = []
            if args.save_skate:
                body_gt.extend(body_stats(joints_ref[i, :int(lengths[i])].numpy()) for i in range(B))
                batch_body = []
            for k in range(args.k):
                rs = model.test_diffusion_forward(batch)
                gen_joints = rs["joints_rst"].detach().cpu()
                gen_root = gen_joints[:, :, 0, [0, 2]].numpy()
                if args.save_skate:
                    batch_body.append([body_stats(gen_joints[i, :int(lengths[i])].numpy()) for i in range(B)])
                if args.save_roots:
                    batch_gen.append(gen_root.astype("float32"))
                for i in range(B):
                    L = int(lengths[i])
                    d = np.linalg.norm(gen_root[i, :L] - gt_root[i, :L], axis=-1)
                    ades[i, k] = d.mean()
                    fdes[i, k] = d[L - 1]
            ade_all.append(ades); fde_all.append(fdes)
            if args.save_skate:
                body_gen.append(np.array(batch_body).transpose(1, 0, 2))  # (B, K, 3)
            if args.save_roots:
                roots_gen.append(np.stack(batch_gen, axis=1))  # (B, K, T, 2)
                roots_gt.append(gt_root.astype("float32"))
                lens_all.extend(int(l) for l in lengths)
            n_cond += B

    ades = np.concatenate(ade_all)  # (N, K)
    fdes = np.concatenate(fde_all)
    print(f"model={args.model} split={args.split} K={args.k} N={n_cond}")
    print(f"ADE_mean  = {ades.mean():.4f}   FDE_mean  = {fdes.mean():.4f}")
    print(f"minADE_{args.k} = {ades.min(axis=1).mean():.4f}   minFDE_{args.k} = {fdes.min(axis=1).mean():.4f}")
    out = f"research/data/ade_fde_{args.model}_{args.split}_k{args.k}.npz"
    # source/folder/name per row: scene-clustered bootstrap and alignment checks need the identity
    paths = np.array(["/".join(Path(p).parts[-3:]) for p in datamodule.test_dataset.sample_paths])
    extra = {}
    if args.save_skate:  # columns: skate ratio, planted fraction, articulation
        extra = dict(body_gen=np.concatenate(body_gen), body_gt=np.array(body_gt))
    if args.save_roots:
        np.savez(out, ades=ades, fdes=fdes, paths=paths,
                 roots_gen=np.concatenate(roots_gen), roots_gt=np.concatenate(roots_gt),
                 lengths=np.array(lens_all), **extra)
    else:
        np.savez(out, ades=ades, fdes=fdes, paths=paths, **extra)
    print("saved", out)


if __name__ == "__main__":
    main()
