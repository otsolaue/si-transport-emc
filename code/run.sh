#!/bin/bash --login
#SBATCH --job-name=si-emc-test
#SBATCH --account=project_2021566 # gpu programming project id
#SBATCH --partition=gputest
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=00:15:00
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes
#SBATCH --output=emc_%j.out

# Quick test of si-transport-emc on one GH200.
# Submit from the Roihu-GPU login node (roihu-gpu.csc.fi):  sbatch run.sh

module load gcc/15.2.0 cuda/13.0.2   # pin versions: build and run with the same toolchain
module list

# Build (does nothing if already up to date; same modules as at compile time)
make || exit 1

nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv

rm -f curve.csv scaling_n.csv fusion.csv tpb.csv

# 1) Velocity-field curve: GPU (1M electrons) and CPU reference (20k electrons, 1 core)
srun ./emc --fields 0.5,1,2,3,5,7,10,20,30,50,70,100 --csv curve.csv

# 2) Throughput vs ensemble size (GPU only)
for n in 1000 10000 30000 100000 300000 1000000 4000000 16000000; do
    srun ./emc --n $n --cpu 0 --fields 10 --csv scaling_n.csv
done

# 3) Kernel fusion: sampling steps per launch, at a small ensemble where launch overhead shows
for spl in 1 2 5 10 20 50 100; do
    srun ./emc --n 100000 --cpu 0 --spl $spl --fields 10 --csv fusion.csv
done

# 4) Threads per block
for tpb in 32 64 128 256 512 1024; do
    srun ./emc --tpb $tpb --cpu 0 --fields 10 --csv tpb.csv
done

# Plots (needs numpy + matplotlib; or copy the CSVs to your laptop and run plot.py there)
module load python-data 2>/dev/null && python3 plot.py || echo "plotting skipped: run 'python3 plot.py' where matplotlib is available"
