#!/bin/bash
#SBATCH --job-name=gemma_s2_tail
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --partition=rtx8000
#SBATCH --account=pr_200_general
#SBATCH --output=logs/gemma_s2_tail.%j.out

source ~/.bashrc
conda activate hw4-part-2-nlp
cd /scratch/yw9023/hw4/hw4/hw4-code/part-2-code

python prompting.py \
  --model gemma \
  --shot 2 \
  --experiment_name gemma_s2_tail


