#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mail-type=ALL # required to send email notifcations
#SBATCH --mail-user=${USER} # required to send email notifcations - alternatively, enter an email address
#SBATCH --output=./slurm_out/slurm-%j.out
export PATH=/vol/bitbucket/${USER}/myvenv/bin/:$PATH
# for CephFS - remember to follow Step 2 to create folders
# /vol/gpudata/path-to-folder/myvenv/bin/:$PATH
# the above path could also point to a miniconda install
# if using miniconda, uncomment the below line
source ~/.bashrc
source activate
conda activate uncertainty_components
source /vol/cuda/13.0.0/setup.sh
/usr/bin/nvidia-smi
uptime

# Qwen3.6-27B in bf16 fits one 80GB A100. The model forward is bf16 inside
# export_readouts.py. This job writes readout JSONL only. It does not judge,
# and it does not need an Anthropic key.
#
# The checkout must already contain src/wsbench. This script does not clone
# or pull it. Update /vol/bitbucket/${USER}/workspace-bench first, or point
# WSBENCH_ROOT at a current clone.
#
# Pass exactly one of --fast, --families, or --all.
# --fast is the reference model's frozen smaller subset (fast-after-poetry).
# --families poetry,typo reads only those families.
# --all reads every family. That is the full bank.
# --limit N keeps the first N questions of each family and is not a judged run.

WSBENCH_ROOT=/vol/bitbucket/${USER}/workspace-bench
if [[ ! -f "${WSBENCH_ROOT}/src/wsbench/readplan.py" ]]; then
  echo "${WSBENCH_ROOT} has no src/wsbench."
  echo "Update that checkout, or set WSBENCH_ROOT to a current clone. This script does not pull it."
  exit 1
fi

python3 ./workspace_bench_readouts/export_readouts.py \
  --model qwen3.6-27b \
  --fast \
  --lenses attn_aggr_ov_frob_l2_rms \
  --wsbench-root "${WSBENCH_ROOT}" \
  --device cuda:0

# python3 ./workspace_bench_readouts/export_readouts.py \
#   --model qwen3.6-27b \
#   --families poetry,typo \
#   --lenses logit attn_aggr_ov_frob_l2_rms \
#   --wsbench-root "${WSBENCH_ROOT}" \
#   --device cuda:0

# python3 ./workspace_bench_readouts/export_readouts.py \
#   --model qwen3.5-4b \
#   --families poetry \
#   --lenses logit attn_aggr_ov_frob_l2_rms \
#   --wsbench-root "${WSBENCH_ROOT}" \
#   --device cuda:0
