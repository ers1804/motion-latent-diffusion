# Fig. 4 (CARLA figure), row two replaced, 2026-12-02

Request: Fabian asked for a correctly generated crossing in front of the vehicle. Erik chose the scene.
Result: a correct stop, a correct crossing and one failure case.

## State on Overleaf

Applied on 2026-12-02 on top of Overleaf `bac4bee`. Only files in this folder changed.
`main.tex` and `figure_block.tex` (the caption) are untouched. `figure.pdf` is the only file the paper reads.
The old `panels/08_ego.jpg` and `panels/08_elevated.jpg` are kept but not used any more.
`README.md`, `source_audit.json` and `rotation_adapter_audit.json` still describe the figure of 2026-11-17.
Test: the paper compiles to 8 pages with this file, figure on page 7, same size.

When the paper is synced from the model repository, copy this folder too. Otherwise the walking row comes back.

## What changed

| Row | Before | Now |
|---|---|---|
| 1 | Waymo M441_65, stopping | unchanged (panels byte-identical) |
| 2 | nuScenes M005_1, walking | nuScenes 103_28, crossing (test row 372, not mirrored) |
| 3 | Staged 0008_37, failure | unchanged (panels byte-identical) |

Row two header: "nuScenes, crossing example. The recorded pedestrian and all eight generated samples cross in
front of the waiting vehicle."

## Row two, facts

- Source: `egoped_scene_test_2026-11-30_crossing/00_correct_cross_nuscenes_103_28` (model `rs1_pooled_s1234`,
  epoch 1399, guidance 15, DDIM 50, seeds 0 to 7). Arrays are copied unchanged, hashes in `verification.json`.
- Rendered sample: 3, the root-path medoid, same rule as the other rows.
- The vehicle stands for the first 4 s and has moved 0.5 m at 4.7 s. The recorded pedestrian passes the
  vehicle's line at 3.15 s, the eight samples between 3.10 and 3.55 s, 7.1 to 8.4 m ahead of the vehicle centre.
- Shown instants: 0, 3, 6 s and the clip end (9.7 s), like rows one and three. At 9 s the vehicle is on
  the zebra exactly where the 3 s exposure of the pedestrian stands, so the clip end is used.
- Vehicle exposures: 3 s (waiting) and 9.7 s (past the crossing). Pedestrian exposures: 0, 3, 6, 9.7 s
  in the elevated view and 3, 6 s in the vehicle view (0 s is outside the 68 degree field of view).
- Placement in Town10HD_Opt: one rigid transform for vehicle and pedestrian. The vehicle waits with its
  front at the stop line of the boulevard crossing, lane centre x = -52.3, heading +y. The pedestrian
  walks on the zebra. Nothing was moved independently.
- Cameras: vehicle view at the waiting pose (fov 68, pitch -6). Elevated (-40.0, 8.0, 7.5), yaw -154.1,
  pitch -31, fov 60. Lighting and character as in the other rows.

## Known limits

- The last exposure (9.7 s) leans forward with bent knees. The generated sample does this (torso lean
  8 degrees at the start, 16 degrees at the end, pelvis 6 cm lower). Retargeting adds to it: the left ankle
  is 30 cm off at that frame. Mean limb-direction error over the clip: 6 to 15 degrees for legs, torso and
  upper arms, 24 to 29 degrees for the forearms (the unchanged staged row: 4 to 13 and 14 to 18 degrees). The caption already says that pose artifacts remain.
- Fig. 5 realizes a sample of nuScenes M005_1, which is no longer in Fig. 4. No text refers to that.
