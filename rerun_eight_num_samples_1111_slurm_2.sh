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
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
source ~/.bashrc
source activate
conda activate uncertainty_components
source /vol/cuda/13.0.0/setup.sh
/usr/bin/nvidia-smi
uptime

# Rerun of the eight confidence-transition runs with --num_samples 1111.
# Everything else matches the original configs. Outputs go to new directories
# so the num_samples=111 results are left in place.
# Submit from the repo root: sbatch rerun_eight_num_samples_1111_slurm.sh

set -e

NUM_SAMPLES=1111
TOP15_HEADS=a13,a14,m13,a11,m17,a16,m14,m16,m12,m11,a12,a9,m9,a17,a8
TOP10_HEADS=a13,a14,m13,a11,m17,a16,m14,m16,m12,m11
PROBE_LAYERS=13,11,12,10,14

# componentwise_mass_mean_shift/results/12
# numeric prompt, top 15 heads
mkdir -p componentwise_mass_mean_shift/results/12_num_samples_1111
python3 ./componentwise_mass_mean_shift/run_componentwise_mass_mean_shift.py \
  --model_name mistralai/Mistral-7B-Instruct-v0.1 \
  --input_h5 ./ans_gen/generated_answers_with_processing/1_trivia_mistral_correct/train_verbalised_embeddings.h5 \
  --no-enable_brief \
  --num_samples "${NUM_SAMPLES}" \
  --random_seed 10 \
  --device cuda:0 \
  --dtype bfloat16 \
  --ablate_heads "${TOP15_HEADS}" \
  --dataset trivia_qa \
  --low_conf_threshold 0.1 \
  --high_conf_threshold 0.9 \
  --expected_guess_tokens 5 \
  --expected_probability_tokens 7 \
  --expected_confidence_tokens 5 \
  --alpha 1.0 \
  --intervention_site output \
  --ablation_mode none generated_tokens_mean_replace \
  --semantic_similarity_method xverify \
  --output_json ./componentwise_mass_mean_shift/results/12_num_samples_1111/ablation_results_mini.json

# componentwise_mass_mean_shift/results/xverify/13_trivia_mistral_top_10_x
# numeric prompt, top 10 heads
mkdir -p componentwise_mass_mean_shift/results/xverify/13_trivia_mistral_top_10_x_num_samples_1111
python3 ./componentwise_mass_mean_shift/run_componentwise_mass_mean_shift.py \
  --model_name mistralai/Mistral-7B-Instruct-v0.1 \
  --input_h5 ./ans_gen/generated_answers_with_processing/1_trivia_mistral_correct/train_verbalised_embeddings.h5 \
  --no-enable_brief \
  --num_samples "${NUM_SAMPLES}" \
  --random_seed 10 \
  --device cuda:0 \
  --dtype bfloat16 \
  --ablate_heads "${TOP10_HEADS}" \
  --dataset trivia_qa \
  --low_conf_threshold 0.1 \
  --high_conf_threshold 0.9 \
  --expected_guess_tokens 5 \
  --expected_probability_tokens 7 \
  --expected_confidence_tokens 5 \
  --alpha 1.0 \
  --intervention_site output \
  --ablation_mode none generated_tokens_mean_replace \
  --semantic_similarity_method xverify \
  --output_json ./componentwise_mass_mean_shift/results/xverify/13_trivia_mistral_top_10_x_num_samples_1111/ablation_results_mini.json

# componentwise_mass_mean_shift/results/14_trivia_mistral_ling_top_15
# linguistic prompt, top 15 heads, direction from the numeric TriviaQA h5
mkdir -p componentwise_mass_mean_shift/results/14_trivia_mistral_ling_top_15_num_samples_1111
python3 ./componentwise_mass_mean_shift/run_componentwise_mass_mean_shift.py \
  --model_name mistralai/Mistral-7B-Instruct-v0.1 \
  --input_h5 ./ans_gen/generated_answers_with_processing/11_trivia_mistral_ling/train_verbalised_embeddings.h5 \
  --direction_input_h5 ./ans_gen/generated_answers_with_processing/1_trivia_mistral_correct/train_verbalised_embeddings.h5 \
  --direction_low_conf_threshold 0.1 \
  --direction_high_conf_threshold 0.9 \
  --no-enable_brief \
  --num_samples "${NUM_SAMPLES}" \
  --random_seed 10 \
  --device cuda:0 \
  --dtype bfloat16 \
  --ablate_heads "${TOP15_HEADS}" \
  --dataset trivia_qa \
  --low_conf_threshold 0.1 \
  --high_conf_threshold 0.9 \
  --expected_guess_tokens 5 \
  --expected_probability_tokens 7 \
  --expected_confidence_tokens 5 \
  --alpha 1.0 \
  --intervention_site output \
  --ablation_mode none generated_tokens_mean_replace \
  --semantic_similarity_method xverify \
  --linguistic_confidence_prompt \
  --output_json ./componentwise_mass_mean_shift/results/14_trivia_mistral_ling_top_15_num_samples_1111/ablation_results_mini.json

# componentwise_mass_mean_shift/results/xverify/17_trivia_mistral_ling_top_10_x
# linguistic prompt, top 10 heads, direction from the numeric TriviaQA h5
mkdir -p componentwise_mass_mean_shift/results/xverify/17_trivia_mistral_ling_top_10_x_num_samples_1111
python3 ./componentwise_mass_mean_shift/run_componentwise_mass_mean_shift.py \
  --model_name mistralai/Mistral-7B-Instruct-v0.1 \
  --input_h5 ./ans_gen/generated_answers_with_processing/11_trivia_mistral_ling/train_verbalised_embeddings.h5 \
  --direction_input_h5 ./ans_gen/generated_answers_with_processing/1_trivia_mistral_correct/train_verbalised_embeddings.h5 \
  --direction_low_conf_threshold 0.1 \
  --direction_high_conf_threshold 0.9 \
  --no-enable_brief \
  --num_samples "${NUM_SAMPLES}" \
  --random_seed 10 \
  --device cuda:0 \
  --dtype bfloat16 \
  --ablate_heads "${TOP10_HEADS}" \
  --dataset trivia_qa \
  --low_conf_threshold 0.1 \
  --high_conf_threshold 0.9 \
  --expected_guess_tokens 5 \
  --expected_probability_tokens 7 \
  --expected_confidence_tokens 5 \
  --alpha 1.0 \
  --intervention_site output \
  --ablation_mode none generated_tokens_mean_replace \
  --semantic_similarity_method xverify \
  --linguistic_confidence_prompt \
  --output_json ./componentwise_mass_mean_shift/results/xverify/17_trivia_mistral_ling_top_10_x_num_samples_1111/ablation_results_mini.json

