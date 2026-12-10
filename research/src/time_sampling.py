#!/usr/bin/env python3
"""Sampling time of a diffusion model: vehicle trajectory in, 3D joints out.

One call of the timed function runs the ego encoder, the reverse diffusion (with classifier-free guidance when
the scale is above 1), the VAE decoder and the conversion of the features to joints. The batch carries no
recorded motion, so the encodings that test_diffusion_forward adds for the metrics are not part of the time.
The joints stay on the device of the model, a copy to the host is not timed.

The time of one call at batch size 1 is the latency of one motion. The time per motion at a larger batch size is
throughput and must not be quoted as the time to sample one motion.

The windows are the first full-length windows of the validation partition. Their content does not enter the
result, only their number and length do, so the test partition is not read.

Usage (slurm/resplit/time_sampling.sh):
  python research/src/time_sampling.py --model rs1_pooled_s1234_ep1399 --cfg <yaml> --ckpt <ckpt> --guidance 15 1
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

FPS = 20
SCAN = 512  # windows read to find full-length ones


def pick_full_length(lengths, count):
    """Indices of the first `count` windows that have the largest length in `lengths`."""
    lengths = np.asarray(lengths)
    full = np.flatnonzero(lengths == lengths.max())
    if len(full) < count:
        raise ValueError(f"only {len(full)} of {len(lengths)} windows have the full length, {count} are needed")
    return full[:count]


def summarize(seconds, batch):
    """Median and spread of the time of one call and the time per motion, in milliseconds."""
    ms = 1000.0 * np.asarray(seconds, dtype=float)
    return dict(median=float(np.median(ms)), low=float(np.percentile(ms, 5)), high=float(np.percentile(ms, 95)),
                per_motion=float(np.median(ms)) / batch, calls=len(ms))


def timed_calls(call, warmup, repeats, synchronize):
    """Seconds of `repeats` calls after `warmup` calls that are not counted."""
    for _ in range(warmup):
        call()
    seconds = []
    for _ in range(repeats):
        synchronize()
        start = time.perf_counter()
        call()
        synchronize()
        seconds.append(time.perf_counter() - start)
    return seconds


def set_guidance(model, scale):
    """The scale is read at construction; both attributes decide the path of the reverse diffusion."""
    model.guidance_scale = float(scale)
    model.do_classifier_free_guidance = float(scale) > 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="name printed with the result")
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--guidance", type=float, nargs="+", default=[15.0])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=30)
    args = ap.parse_args()

    from eval_ade_fde import NAS, SCENE
    roots = f"[{NAS}/data/diffusion/ava, {NAS}/data/diffusion/nuscenes, {NAS}/data/diffusion/waymo]"
    overrides = [
        f"DATASET.EGOMOTION.ROOT={roots}",
        f"DATASET.EGOMOTION.MEAN_STD_PATH={SCENE}",
        f"DATASET.EGOMOTION.EGO_MEAN_STD_PATH={SCENE}",
        "DATASET.EGOMOTION.SCENE_SPLIT=True",
        "DATASET.EGOMOTION.INTERACTION_CROP=False",
        "DATASET.EGOMOTION.INTERACTION_WEIGHTED_SAMPLING=False",
        "DATASET.EGOMOTION.DETERMINISTIC_CROP=True",
        f"TEST.CHECKPOINTS={args.ckpt}",
        "METRIC.TYPE=['EgoMotionMetrics']",
        "TEST.REPLICATION_TIMES=1",
        "TEST.SPLIT=val",
        f"model.guidance_scale={args.guidance[0]}",
    ]
    sys.argv = ["time_sampling", "--cfg", args.cfg, "--nodebug", "--overrides"] + overrides

    from mld.config import parse_args
    from mld.data.EgoMotion import ego_motion_collate
    from mld.data.get_data import get_datasets
    from mld.models.get_model import get_model
    import pytorch_lightning as pl

    cfg = parse_args(phase="test")
    cfg.FOLDER = "results"
    pl.seed_everything(cfg.SEED_VALUE)
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    synchronize = torch.cuda.synchronize if cuda else (lambda: None)

    datamodule = get_datasets(cfg, logger=None, phase="test")[0]
    model = get_model(cfg, datamodule)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu")["state_dict"])
    model = model.to(device).eval()
    datamodule.setup(stage="test")
    dataset = datamodule.test_dataset

    scanned = [dataset[i] for i in range(min(SCAN, len(dataset)))]
    chosen = pick_full_length([row["length"] for row in scanned], max(args.batches))
    frames = int(scanned[chosen[0]]["length"])
    steps = int(cfg.model.scheduler.num_inference_timesteps)

    print(f"model={args.model} device={torch.cuda.get_device_name(0) if cuda else 'cpu'} torch={torch.__version__}")
    print(f"window: {frames} frames ({frames / FPS:.1f} s at {FPS} Hz), {steps} denoising steps, "
          f"{args.warmup} warm-up calls, {args.repeats} timed calls, joints stay on the device")
    print("guidance  batch  median ms  5%..95% ms       ms per motion (batch 1: latency, else throughput)", flush=True)
    for scale in args.guidance:
        set_guidance(model, scale)
        for size in args.batches:
            batch = ego_motion_collate([scanned[i] for i in chosen[:size]])
            batch.pop("motion")  # without it the model does not encode a reference for the metrics
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            assert len(batch["length"]) == size and set(batch["length"]) == {frames}
            with torch.no_grad():
                out = model.test_diffusion_forward(batch)
                assert out["joints_rst"].shape[:2] == (size, frames), out["joints_rst"].shape
                seconds = timed_calls(lambda: model.test_diffusion_forward(batch), args.warmup, args.repeats, synchronize)
            s = summarize(seconds, size)
            print(f"{scale:8g}  {size:5d}  {s['median']:9.1f}  {s['low']:7.1f}..{s['high']:<7.1f}  {s['per_motion']:9.2f}", flush=True)


if __name__ == "__main__":
    main()
