#!/bin/bash
# Slurm job options (name, compute nodes, job time)

#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --array=21-39

# Replace [budget code] below with your budget code (e.g. t01)
#SBATCH --account=sc122
# We use the "standard" partition as we are running on CPU nodes
#SBATCH --partition=standard
# We use the "standard" QoS as our runtime is less than 4 days
#SBATCH --qos=standard

module load gcc
module load anaconda

# Change to the submission directory
cd $SLURM_SUBMIT_DIR

id=$((SLURM_ARRAY_TASK_ID+1))
./run.sh $id
