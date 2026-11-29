#!/bin/bash
#SBATCH --account=p_biomol_gen --partition=capella --nodes=1 --ntasks=1
#SBATCH --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=3:00:00
#SBATCH --job-name=d2p_agrad --output=/data/horse/ws/vito813i-d2p/logs/agrad_%j.out
source /home/h9/vito813i/Drift2Prior/slurm/common.sh
T=$D2P/runs/theory_alpha
$PY scripts/alpha_grad.py --ckpt $T/alpha_ckpt_0140000.pt --ckpt $T/gauss_ckpt_0140000.pt \
  --prior_state_from $T/alpha_ckpt_0140000.pt --out $T/alpha_grad_140k.json
