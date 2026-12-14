# Action plan, Overleaf comments of 2026-12-09 (Prof. Flohr)

Input: the Overleaf export of 2026-12-10 with 23 comment threads. Five are older (teaser of 2026-11-13, four of
Mohan from 2026-11-24) and were answered in `paper_ral/CHANGES_2026-11-26.md`. Eighteen are new, all from
Prof. Flohr on 2026-12-09. `paper_ral/main.tex` (commit 365f1f4) matches the Overleaf text at every commented
place.

## The new comments

| Where | Comment | Plan |
|---|---|---|
| IV-A, yaw normalization | Reaction to the vehicle or only to the road direction? Add a baseline that gets the angle and the distance to the vehicle path, with ROC area and Brier | Geometry baseline, protocol below |
| Table II | At w=1 EgoPed ties the prior on energy and no longer beats retrieval on ECS. Full row for w=1, energy score in every row, contrasts against retrieval | All numbers are on record (`data/energy_retrieval_scene_test.txt`, test FID at w=1 in `review_action_plan_2026-11-13.md`), tables II and III rebuilt |
| Table II caption | Why different guidance, it affects FID and ADE | Guidance column, matched-guidance check on validation, protocol below |
| Results | Parameter count, sampling time, compute time | Counts from the checkpoints, time per seed from the job logs, a timing job for sampling |
| Abstract | Undersells, ends on three problems, regressor reads as a loss, other-scene control missing | Rewrite within 1,200 characters |
| Contributions | Too negative, audit not a contribution, regressor numbers out, "best FID" breaks the rule, body-motion claim | Rewrite, release named in the third |
| Introduction | Motivate the use in automotive and robotics | Two or three sentences |
| VI-A | "contrasts" undefined, "before rounding" unclear | Definition in Section V, phrase dropped |
| Discussion, conclusion | Positive first, remedies for the gaps, paragraphs, the release sentence | Rewrite |
| References | et al. only above six authors | IEEE rule in `ral_ctl.bib`, costs 6 lines |

Decisions of Erik, 2026-12-10: the geometry baseline is run. The cuts for the added lines may come from the
PedGen comparison, the last-checkpoint rows of Table IV, the windowing detail in IV-A and the FDE and minFDE
columns. The Waymo part is withheld because of the Waymo license (Section 2(b), March 2025, modified copies only
to registered users), and the paper may say so.

## Geometry baseline (protocol, fixed 2026-12-10 before any of its numbers was computed)

**Question.** How well do two numbers of the initial geometry predict whether the recorded pedestrian stops,
compared with the stop frequency of EgoPed's samples? The prior never sees the vehicle, so a gain over the prior
could come from the direction of the road alone.

**Known before.** `data/coupling_breakdown_scene_test.txt`: the stopping rate of the angle class, fitted on four
of five folds of the test scenes, has ROC area 0.649 and Brier 0.177 on test (EgoPed 0.698 and 0.180), and
EgoPed's ECS within the angle classes is 0.174 [0.073, 0.260].

**Inputs of the baseline**, both in the window frame of the dumps (pedestrian at the origin, facing +z at the
window start), as in `coupling_breakdown.py`, section 3:
- the angle between the vehicle's direction of travel and the pedestrian's facing axis (`travel_angle`,
  constants unchanged, undefined if the vehicle hardly moves),
- the distance between the pedestrian's position at the window start and the nearest point of the vehicle path
  within the window.

**Fitting data.** The training partition of `scene_split_v1`, one fixed window per sequence by the window rule
of the held-out partitions, tracks under 2 s left out, mirrored copies included. The label is the stop of the
recorded root path of the window (`is_stopping`, 0.2 m/s for 1 s).

**Two models**, both fixed here:
- A, logistic regression. logit p = b0 + b1 angle/90 + b2 [vehicle hardly moves] + b3 log(1 + distance in m),
  the angle term is zero when the angle is undefined. Maximum likelihood.
- B, table. The stopping rate of the training windows in the same cell of six angle classes (0-10, 10-20, 20-40,
  40-60, 60-90 degrees, hardly moves) and four distance classes (quartiles of the training distances), shrunk
  toward the training rate with 10 pseudo-observations.

The one with the lower Brier score on validation is the geometry baseline. Both are printed on both partitions.
The fitted baseline is written to `data/geometry_baseline_fit.json` by the validation run, and the test run
reads it and fits nothing.

**Scores.** ROC area, Brier score, ECS and mean stated stop probability, beside EgoPed, Full sequence and the
prior (ROC area of the stop frequency over K=5 samples as the mean over seeds, Brier with the sampling noise
removed, as in the paper).

**Contrasts under the rule of the paper** (2,000 scene-bootstrap draws, `coupling_breakdown.Bootstrap`, the
baseline is one run, so three seed pairs): EgoPed minus baseline on ROC area (primary) and on the Brier score.

**Secondary, printed either way.**
1. EgoPed's and the prior's ECS within the 24 cells of model B, weighted by cell size, with its interval. It
   extends the number within angle classes that the paper has.
2. Model A with the angle alone and with the distance alone.
3. Both models with the two inputs computed from the vehicle path as the model receives it (the frame of the
   track's first pose, which differs for the 43% of windows that start later).

**Test.** One run after the validation report is read. Whatever it shows goes into the paper or into this file.

## Matched guidance (validation only)

Table II reports each model at the guidance selected by validation FID (15, 15, 5, 10). The validation dumps of
the four main models exist at 5, 10 and 15 for the selected checkpoints. `matched_guidance.py` prints ADE,
minADE, ECS and corrected Brier per model and guidance, and the contrasts of the recipe (with against without
IA) and of the encoder at each matched guidance under the rule. No test dump at another guidance exists and
none is made.

## Results (2026-12-10)

Later decisions of Erik the same day: the references follow the IEEE rule now, Fig. 5 is approved for
publication and is the named remedy for the pose labels in the discussion.
The everyday drives are not released with this paper because they belong to a larger dataset that is released
separately, and the conclusion says so. The `publication_approved` flag in the provenance file of Fig. 5 is
left as it is. Sampling time is measured by one short job on the cluster (`src/time_sampling.py`,
`slurm/resplit/time_sampling.sh`, validation windows only).

### Geometry baseline

Code `research/src/geometry_baseline.py`, tests `test_geometry_baseline.py`, read by an independent reviewer
before the validation run (no critical or high finding, two medium ones on windows without a vehicle position and
on non-finite inputs worked in before any number was kept). Reports `data/geometry_baseline_scene_val.txt` and
`data/geometry_baseline_scene_test.txt`, fit `data/geometry_baseline_fit.json`. The fit is on 9,038 training
windows, none without a vehicle position. Validation selected the table (Brier 0.1573 against 0.1585 for the
logistic regression). The test run was made once.

| Predictor of the recorded stop | ROC area, validation | Brier, validation | ROC area, test | Brier, test |
|---|---|---|---|---|
| EgoPed samples | 0.749 | 0.156 | 0.698 | 0.180 |
| Full sequence samples | 0.738 | 0.157 | 0.698 | 0.162 |
| Prior samples | 0.543 | 0.168 | 0.533 | 0.177 |
| Table of angle and distance (the baseline) | 0.724 | 0.157 | 0.723 | 0.160 |
| Logistic regression, angle and distance | 0.719 | 0.158 | 0.704 | 0.166 |
| Logistic regression, angle alone | 0.737 | 0.158 | 0.695 | 0.170 |
| Logistic regression, distance alone | 0.490 | 0.178 | 0.591 | 0.180 |

- **EgoPed against the baseline is level under the rule on both partitions.** ROC area +0.025 [-0.028, +0.082]
  on validation and -0.026 [-0.095, +0.044] on test, Brier +0.001 [-0.021, +0.024] and -0.020 [-0.046, +0.003].
  Two numbers of the start geometry, in effect the angle, predict the recorded stop as well as the samples do.
- **Within the 24 cells of the table EgoPed keeps part of its score.** ECS 0.277 [0.162, 0.408] on validation
  (overall 0.363) and 0.159 [0.061, 0.242] on test (overall 0.308). The prior has 0.029 and 0.031. EgoPed minus
  prior within the cells meets the rule on both partitions (+0.247 and +0.128).
- The inputs in the frame the model receives give the same picture (table 0.730 and 0.724).
- ECS of a stated probability is low by construction (0.12 to 0.14 for the table), because the score rewards
  sharp statements. The ROC area and the Brier score are the comparison.
- In the paper: VI-E, the abstract ("up to half of it is explained by path geometry", half on test and a
  quarter on validation), the discussion and the disclosure sentence of Section V. The paper calls the two
  inputs path geometry, because the distance is to the nearest point of the vehicle path in the whole window. The 10 degree rule and the number within angle classes left VI-E,
  the table supersedes them.

### Matched guidance (`data/matched_guidance_scene_val.txt`)

EgoPed keeps its lead over Full sequence on ADE and ECS under the rule at 5, 10 and 15. IA worsens minADE and
ECS for both encoders under the rule at each scale, and ADE for EgoPed. EgoPed+IA against Full sequence+IA
depends on the scale (level at 5, Full sequence+IA better on ADE and minADE at 15), which the paper does not
claim either way.

### Guidance 1 and the tables

The test FID at guidance 1 was already on record (2026-11-18). Diversity and MM were read from the same metric
files on Helma, nothing was run (`data/resplit_test_guidance1_fid.txt`). `research/src/table_contrasts.py`
prints every row of Table III with the energy score from the stored dumps
(`data/table3_contrasts_scene_test.txt`). The rows that were in the paper come out unchanged, two interval
bounds were off by one in the last digit (-0.04 is -0.03, 0.00 is -0.00).

### Model size (`data/model_size.txt`)

Denoiser 8.0 M parameters, ego encoder 3.3 M, VAE 18.0 M. Training time from the job accounting (`data/training_time.txt`), each job on one H100: VAE 48 h 53 min, pooled
encoder 2 h 44 min, diffusion 46 h 19 min per EgoPed seed and 35 h 55 min per Full sequence seed. Sampling time
(`data/sampling_time.txt`, job 1596050, one H100, 50 DDIM steps, joints stay on the GPU): EgoPed at guidance 15
needs 0.16 s for one 9.8 s motion and 0.23 s for 32 (7.0 ms per motion), at guidance 1 0.16 s and 6.2 ms.
Full sequence at guidance 15 needs 0.18 s and 17.5 ms per motion.
