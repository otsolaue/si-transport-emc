#!/bin/bash --login
#SBATCH --job-name=si-emc-wp4
#SBATCH --account=project_2021566 # gpu programming project id
#SBATCH --partition=gputest
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=00:15:00
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes
#SBATCH --output=emc_%j.out

# WP4: warp-shuffle reduction (./emc) vs v0's shared-memory tree (./emc_tree), same seed and settings.
#   sbatch bench_wp4.sh
# Results: results/wp4_<jobid>_{shuffle,tree}_{tpb,n}.csv. The tree build is expected to fail at 1024 threads/block.

module load gcc/15.2.0 cuda/13.0.2
make -B emc emc_tree || exit 1
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv
mkdir -p results
R=results/wp4_$SLURM_JOB_ID

for v in shuffle tree; do
    exe=./emc; [ $v = tree ] && exe=./emc_tree
    # 1) Threads per block, 1M electrons at 10 kV/cm
    for tpb in 32 64 128 256 512 1024; do
        srun $exe --n 1000000 --cpu 0 --tpb $tpb --fields 10 --seed 1 --csv ${R}_${v}_tpb.csv \
            || echo "$v tpb=$tpb failed"
    done
    # 2) Benchmark configuration from PLAN.md
    for n in 1000000 16000000; do
        srun $exe --n $n --cpu 0 --tpb 256 --spl 10 --fields 1,10,100 --seed 1 --csv ${R}_${v}_n.csv \
            || echo "$v n=$n failed"
    done
done
