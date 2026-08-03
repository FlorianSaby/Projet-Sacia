#!/bin/bash
#SBATCH --job-name=training
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpu_p6
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --constraint=h100
#SBATCH --account=sos@h100
#SBATCH --cpus-per-task=64
#SBATCH --hint=nomultithread
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail

module purge
module load arch/h100 pytorch-gpu/py3/2.7.0

# Nombre de nœuds et de GPUs par nœud
nodes_list=$(scontrol show hostnames $SLURM_JOB_NODELIST)
num_nodes=$(echo "$nodes_list" | wc -l)

if [ -z "$SLURM_GPUS_ON_NODE" ]; then
    # Cas où la variable n'est pas définie (vieilles versions de Slurm)
    gpus_per_node=$(echo $SLURM_JOB_GPUS | tr "," "\n" | wc -l)
else
    gpus_per_node=$SLURM_GPUS_ON_NODE
fi


echo "Nœuds alloués :"
echo "$nodes_list"
echo "Lancement sur $num_nodes nœud(s) avec $gpus_per_node GPU(s) par nœud"
echo "Python utilisé : $(which python)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-non défini}"

# Utiliser srun pour lancer torchrun sur CHAQUE nœud
srun python -u train.py

