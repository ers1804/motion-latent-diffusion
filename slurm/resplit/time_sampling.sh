#!/bin/bash -l
#SBATCH --job-name=rs1_time
#SBATCH --output=/hnvme/workspace/v103fe12-ped_gen/outputs/rs1_time_%j.txt
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --partition=h100
#SBATCH --export=NONE

# Sampling time of the two encoders at their selected checkpoints (research/src/time_sampling.py).
# Reads validation windows only. usage: sbatch slurm/resplit/time_sampling.sh
source /hnvme/workspace/v103fe12-ped_gen/motion-latent-diffusion/slurm/resplit/_env.sh
extract_data || exit 1
cd "$REPO"
export EGOPED_NAS=$TMPDIR

time_one() {  # <run name> <config> <epoch> <guidance scales...>
    local name=$1 cfg=$2 epoch=$3; shift 3
    local ckpt=$MODELS/mld/$name/checkpoints/epoch=$epoch.ckpt
    [[ -f "$ckpt" ]] || { echo "missing $ckpt"; return 1; }
    python -u research/src/time_sampling.py --model "${name}_ep${epoch}" --cfg "$cfg" --ckpt "$ckpt" --guidance "$@"
}

time_one rs1_pooled_s1234 configs/config_ego_motion_new_vae_stoch.yaml 1399 15 1 || exit 1
time_one rs1_egoped_s1234 configs/config_ego_motion_new_vae_stoch_latent_4_trans_dec.yaml 1799 15 || exit 1
