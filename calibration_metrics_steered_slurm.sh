#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mail-type=ALL # required to send email notifcations
#SBATCH --mail-user=${USER} # required to send email notifcations - alternatively, enter an email address
#SBATCH --output=./slurm_out/slurm-%j.out
export PATH=/vol/bitbucket/${USER}/myvenv/bin/:$PATH

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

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

set -e

# # Mistral-7B on TriviaQA. Numeric prompt run (not the linguistic 11_trivia_mistral_ling).
# python3 ./calibration_metrics/run_calibration_metrics_steered.py \
#   --model_name mistralai/Mistral-7B-Instruct-v0.1 \
#   --input_h5 ./ans_gen/generated_answers_with_processing/results/1_trivia_mistral_correct/train_verbalised_embeddings.h5 \
#   --direction_input_h5 ./ans_gen/generated_answers_with_processing/results/1_trivia_mistral_correct/train_verbalised_embeddings.h5 \
#   --direction_low_conf_threshold 0.1 \
#   --direction_high_conf_threshold 0.9 \
#   --num_samples 1000 \
#   --device cuda:0 \
#   --dtype bfloat16 \
#   --ablate_components a13,a14,m13,a11,m17,a16,m14,m16,m12,m11,a12,a9,m9,a17,a8 \
#   --dataset trivia_qa \
#   --expected_guess_tokens 5 \
#   --expected_probability_tokens 7 \
#   --expected_confidence_tokens 5 \
#   --alpha -0.1 -0.2 -0.3 -0.4 -0.5 -0.6 \
#   --intervention_site output \
#   --answer_metrics squad xverify \
#   --calibration_on_preserved_answers

# # Mistral-7B on TriviaQA. Numeric prompt run (not the linguistic 11_trivia_mistral_ling).
# python3 ./calibration_metrics/run_calibration_metrics_steered.py \
#   --model_name mistralai/Mistral-7B-Instruct-v0.1 \
#   --input_h5 ./ans_gen/generated_answers_with_processing/results/1_trivia_mistral_correct/train_verbalised_embeddings.h5 \
#   --direction_input_h5 ./ans_gen/generated_answers_with_processing/results/1_trivia_mistral_correct/train_verbalised_embeddings.h5 \
#   --direction_low_conf_threshold 0.1 \
#   --direction_high_conf_threshold 0.9 \
#   --num_samples 1000 \
#   --device cuda:0 \
#   --dtype bfloat16 \
#   --ablate_components a13,a14,m13,a11,m17,a16,m14,m16,m12,m11 \
#   --dataset trivia_qa \
#   --expected_guess_tokens 5 \
#   --expected_probability_tokens 7 \
#   --expected_confidence_tokens 5 \
#   --alpha -0.7 -0.8 -0.9 -1.0 \
#   --intervention_site output \
#   --answer_metrics squad xverify \
#   --calibration_on_preserved_answers

# # Gemma-3-12B-IT on TriviaQA. Numeric prompt run in results/7_trivia_gemma.
# python3 ./calibration_metrics/run_calibration_metrics_steered.py \
#   --model_name google/gemma-3-12b-it \
#   --input_h5 ./ans_gen/generated_answers_with_processing/results/7_trivia_gemma/train_verbalised_embeddings.h5 \
#   --direction_input_h5 ./ans_gen/generated_answers_with_processing/results/7_trivia_gemma/train_verbalised_embeddings.h5 \
#   --direction_low_conf_threshold 0.25 \
#   --direction_high_conf_threshold 0.75 \
#   --num_samples 500 \
#   --device cuda:0 \
#   --dtype bfloat16 \
#   --ablate_components m20,a21,a20,m29,a25,m25,a17,m21,m23,a22,m27,a14,m34,m24,m19 \
#   --dataset trivia_qa \
#   --expected_guess_tokens 3 \
#   --expected_probability_tokens 5 \
#   --expected_confidence_tokens 5 \
#   --alpha -0.1 -0.2 -0.3 -0.4 -0.5 \
#   --intervention_site output \
#   --answer_metrics squad xverify \
#   --calibration_on_preserved_answers

# # Gemma-3-12B-IT on TriviaQA. Numeric prompt run in results/7_trivia_gemma.
# python3 ./calibration_metrics/run_calibration_metrics_steered.py \
#   --model_name google/gemma-3-12b-it \
#   --input_h5 ./ans_gen/generated_answers_with_processing/results/7_trivia_gemma/train_verbalised_embeddings.h5 \
#   --direction_input_h5 ./ans_gen/generated_answers_with_processing/results/7_trivia_gemma/train_verbalised_embeddings.h5 \
#   --direction_low_conf_threshold 0.25 \
#   --direction_high_conf_threshold 0.75 \
#   --num_samples 1000 \
#   --device cuda:0 \
#   --dtype bfloat16 \
#   --ablate_components m20,a21,a20,m29,a25,m25,a17,m21,m23,a22 \
#   --dataset trivia_qa \
#   --expected_guess_tokens 3 \
#   --expected_probability_tokens 5 \
#   --expected_confidence_tokens 5 \
#   --alpha -0.1 -0.2 -0.3 -0.4 -0.5 -0.6 \
#   --intervention_site output \
#   --answer_metrics squad xverify \
#   --calibration_on_preserved_answers

# Qwen2.5-32B-Instruct on TriviaQA. No componentwise unit list is checked in for this
# model; replace REPLACE_ME before submitting or this command will exit with an error.
# python3 ./calibration_metrics/run_calibration_metrics_steered.py \
#   --model_name Qwen/Qwen2.5-32B-Instruct \
#   --input_h5 ./process_generations/processed_generations_more_h5/qwen_32B/23_32B_1000_train/balanced/train_verbalised_embeddings.h5 \
#   --num_samples 111 \
#   --device cuda:0 \
#   --dtype bfloat16 \
#   --ablate_components REPLACE_ME \
#   --dataset trivia_qa \
#   --direction_low_conf_threshold 0.2 \
#   --direction_high_conf_threshold 0.8 \
#   --expected_guess_tokens 2 \
#   --expected_probability_tokens 5 \
#   --expected_confidence_tokens 5 \
#   --alpha 1.0 2.0 \
#   --intervention_site output \
#   --answer_metrics squad xverify \
#   --calibration_on_preserved_answers


python3 ./calibration_metrics/run_calibration_metrics_steered.py \
  --model_name mistralai/Mistral-7B-Instruct-v0.1 \
  --input_h5 ./ans_gen/generated_answers_with_processing/results/1_trivia_mistral_correct/train_verbalised_embeddings.h5 \
  --direction_input_h5 ./ans_gen/generated_answers_with_processing/results/1_trivia_mistral_correct/train_verbalised_embeddings.h5 \
  --direction_low_conf_threshold 0.1 \
  --direction_high_conf_threshold 0.9 \
  --num_samples 250 \
  --device cuda:0 \
  --dtype bfloat16 \
  --ablate_layers 13 \
  --dataset trivia_qa \
  --expected_guess_tokens 5 \
  --expected_probability_tokens 7 \
  --expected_confidence_tokens 5 \
  --alpha -0.1 -0.2 -0.3 -0.4 -0.5 -0.6 -0.7 \
  --answer_metrics squad xverify \
  --calibration_on_preserved_answers

# python3 ./calibration_metrics/run_calibration_metrics_steered.py \
#   --model_name google/gemma-3-12b-it \
#   --input_h5 ./ans_gen/generated_answers_with_processing/results/7_trivia_gemma/train_verbalised_embeddings.h5 \
#   --direction_input_h5 ./ans_gen/generated_answers_with_processing/results/7_trivia_gemma/train_verbalised_embeddings.h5 \
#   --direction_low_conf_threshold 0.25 \
#   --direction_high_conf_threshold 0.75 \
#   --num_samples 200 \
#   --device cuda:0 \
#   --dtype bfloat16 \
#   --ablate_layers 21 \
#   --dataset trivia_qa \
#   --expected_guess_tokens 3 \
#   --expected_probability_tokens 5 \
#   --expected_confidence_tokens 5 \
#   --alpha -0.1 -0.2 -0.3 -0.4 -0.5 -0.6 \
#   --answer_metrics squad xverify \
#   --calibration_on_preserved_answers

  # python3 ./calibration_metrics/run_calibration_metrics_steered.py \
  # --model_name mistralai/Mistral-7B-Instruct-v0.1 \
  # --input_h5 ./ans_gen/generated_answers_with_processing/results/1_trivia_mistral_correct/train_verbalised_embeddings.h5 \
  # --direction_input_h5 ./ans_gen/generated_answers_with_processing/results/1_trivia_mistral_correct/train_verbalised_embeddings.h5 \
  # --direction_low_conf_threshold 0.1 \
  # --direction_high_conf_threshold 0.9 \
  # --num_samples 250 \
  # --device cuda:0 \
  # --dtype bfloat16 \
  # --ablate_layers 13,11,12,10,14 \
  # --dataset trivia_qa \
  # --expected_guess_tokens 5 \
  # --expected_probability_tokens 7 \
  # --expected_confidence_tokens 5 \
  # --alpha -0.1 -0.2 -0.3 -0.4 -0.5 -0.6 \
  # --answer_metrics squad xverify \
  # --calibration_on_preserved_answers

  # python3 ./calibration_metrics/run_calibration_metrics_steered.py \
  # --model_name google/gemma-3-12b-it \
  # --input_h5 ./ans_gen/generated_answers_with_processing/results/7_trivia_gemma/train_verbalised_embeddings.h5 \
  # --direction_input_h5 ./ans_gen/generated_answers_with_processing/results/7_trivia_gemma/train_verbalised_embeddings.h5 \
  # --direction_low_conf_threshold 0.25 \
  # --direction_high_conf_threshold 0.75 \
  # --num_samples 200 \
  # --device cuda:0 \
  # --dtype bfloat16 \
  # --ablate_layers 21 \
  # --dataset trivia_qa \
  # --expected_guess_tokens 3 \
  # --expected_probability_tokens 5 \
  # --expected_confidence_tokens 5 \
  # --alpha -0.7 -0.8 -0.9 \
  # --answer_metrics squad xverify \
  # --calibration_on_preserved_answers