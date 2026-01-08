#!/bin/bash -l

#SBATCH --job-name=eczema_uni
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:rtx3080
#SBATCH --partition=rtx3080
#SBATCH --time=6:00:00
#SBATCH --export=NONE
#SBATCH --output=logs/eczema_%j.out
#SBATCH --error=logs/eczema_%j.err

unset SLURM_EXPORT_ENV

# set number of threads to requested cpus-per-task
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK

# === Activate your environment ===
# adapt this part to how you normally activate (eczema_env)

# Example for conda:
# module load anaconda          # only if your cluster uses modules
# source activate eczema_env

# Or:
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate eczema_env

# If it's a venv:
# source ~/eczema_psoriasis/venv/bin/activate

# Go to your project directory
module load python
conda activate eczema_env
cd ~/eczema_psoriasis

# Run your training script
srun python3 on_the_fly_training.py \
  --labels ./data/slide_labels.csv \
  --fm_name virchow2 \
  --virchow2_ckpt ./models/virchow2_snapshot/pytorch_model.bin \
  --indices_dir ./output/indices \
  --device cuda \
  --max_tiles_per_slide 200 \
  --epochs 30

