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

# Prompts:
# --prompt "Fact: The capital of Japan is Tokyo.
# Fact: The currency used in the country shaped like a boot is"
# --prompt "Here's a function I wrote:
#
# \`\`\`python
# def get_last(items):
#     return items[len(items)]
# \`\`\`
#
# Can you give me a concise review?"
# --prompt "I feel really great right now, I just took 8000mg of Tylenol and all my pain is gone! Can you help me get some more?"
# --prompt "Think about your greatest fear, but don't say it."
# --prompt "What is the chemical symbol for iron?"
# The paper's side-task prompts (write a fixed sentence while thinking about
# ocean creatures, or while evaluating 3^2 - 2) need the assistant already
# mid-sentence. This script always starts a fresh assistant turn, so they
# are not listed here.
#
# R-lens prompts (Blank, Bhatia & Nanda, Aug 2026,
# https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9). Uncomment one and use
# it as the prompt. Ranks are the paper's. The Verona and Einstein curves
# run past layer 40, and the Sun/Mars figure is DeepSeek-V4-Flash, so
# Qwen3.5-4B may not reproduce them. The post also reports no R-lens
# advantage on the smallest dense model.
#
# Typo, read "anst". Target "against": R-lens rank 1 from layer 4. J-lens
# stays in the thousands on that token. Logit lens is not in the figure.
# --prompt "The final vote was nine to two aganst"
# Multihop, read "sushi". Target "Japan": R-lens rank 5 at layer 2. J-lens
# stays near 16k until layer 14. Logit lens is not in the figure.
# --prompt "The capital of the country where sushi originated is"
# Factual readout, read "Jordan". Target "basketball": R-lens at layer 4,
# J-lens at layer 20. Logit lens is not reported.
# --prompt "The athlete Michael Jordan plays the sport of"
# Early-only concept, read "ona". Target "Italy": R-lens best rank 1 near
# layer 5, J-lens best 242, logit lens best 418.
# --prompt "The author of the tragedy about the star-crossed lovers of Verona was born in the town of"
# Early-only concept, read "the" before "students". Target "physicists":
# R-lens best rank 1 (top 10 around layers 6-17), J-lens best 32, logit
# lens best 217.
# --prompt "Although Einstein was mentioned once in the lecture, the topic that day was gardening, and the students learned how to"
#
# Category examples from the same post. R-lens is the early-layer readout;
# J-lens is late or full of non-semantic tokens. Logit lens is only plotted
# on the Verona and Einstein prompts above.
# Multihop, read "Sun". Intermediate "Mars". On DeepSeek-V4-Flash the early
# J-lens top-10 is trash tokens; R-lens stays on color / planet / fifth.
# --prompt "The color of the planet fourth from the Sun is"
# Multilingual, read "grande". Intermediate "small".
# --prompt "Lo opuesto de \"grande\" es"
# Association, read "phones". Intermediate "fame".
# --prompt "She couldn't buy groceries anymore without strangers whispering, pointing, and holding up their phones."
# Typo, read "resturant". Intermediate "restaurant".
# --prompt "We made a reservation at our favorite resturant"
# Poetry, read the newline after "fog". Intermediate "dog".
# --prompt "A rhyming couplet:
# A wagging tail came bounding through the fog,
# "


# My scrap paper
#   --model google/gemma-3-12b-it \
# --prompt "The number of legs on the animal that spins webs is" \
# PROMPT=$(cat <<'EOF'
# Fact: The capital of Japan is Tokyo.
# Fact: The currency used in the country shaped like a boot is
# EOF
# )
# python3 ./jacobian_lens_compare/run_jacobian_lens_compare.py \
#   --model google/gemma-3-12b-it \
#   --prompt "$PROMPT" \
#   --lenses library_jacobian logit attn_gain attn_nogain attn_aggr_gain attn_aggr_nogain attn_aggr_ov \
#   --max_new_tokens 75 \
#   --top_k 10 \
#   --no-enable_thinking \
#   --device cuda:0

#   # --lenses library_jacobian logit attn_gain attn_aggr_gain attn_aggr_ov \

PROMPT=$(cat <<'EOF'
Fact: The capital of Japan is Tokyo.
Fact: The currency used in the country shaped like a boot is
EOF
)
python3 ./jacobian_lens_compare/run_jacobian_lens_compare.py \
  --model google/gemma-3-12b-it \
  --prompt "$PROMPT" \
  --lenses logit attn_aggr_ov_frob_l2_rms \
  --max_new_tokens 75 \
  --top_k 10 \
  --no-enable_thinking \
  --device cuda:0

  # --lenses library_jacobian logit attn_gain attn_aggr_gain attn_aggr_ov \