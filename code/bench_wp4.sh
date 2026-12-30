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

# WP4: block reduction and register cap, each variant with the same seed and settings.
#   v0           shared-memory tree, no register cap (as in v0)
#   tree_cap     shared-memory tree, __launch_bounds__(1024) = at most 64 registers
#   shuffle_nocap  warp shuffle, no register cap
#   shuffle      warp shuffle with the cap (the default build, ./emc)
#   sbatch bench_wp4.sh
# Results: results/wp4_<jobid>_<variant>_{tpb,n}.csv. Builds without the cap are expected to fail at 1024 threads/block.

module load gcc/15.2.0 cuda/13.0.2
NVCC_FLAGS="-O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -Xcompiler -mcpu=grace -Xptxas -v"
declare -A DEFS=([v0]="-DREDUCE_TREE -DSTEP_UNBOUNDED" [tree_cap]="-DREDUCE_TREE"
                 [shuffle_nocap]="-DSTEP_UNBOUNDED" [shuffle]="")
VARIANTS="v0 tree_cap shuffle_nocap shuffle"
for v in $VARIANTS; do
    echo "== build $v: ${DEFS[$v]}"
    nvcc ${DEFS[$v]} -o emc_$v main.cu support.cu $NVCC_FLAGS 2>&1 | grep -A3 _Z11step_kernel | grep -E "registers|spill" || exit 1
done
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv
mkdir -p results
R=results/wp4_$SLURM_JOB_ID

for v in $VARIANTS; do
    # 1) Threads per block, 1M electrons at 10 kV/cm
    for tpb in 32 64 128 256 512 1024; do
        srun ./emc_$v --n 1000000 --cpu 0 --tpb $tpb --fields 10 --seed 1 --csv ${R}_${v}_tpb.csv \
            || echo "$v tpb=$tpb failed"
    done
    # 2) Benchmark configuration from PLAN.md
    for n in 1000000 16000000; do
        srun ./emc_$v --n $n --cpu 0 --tpb 256 --spl 10 --fields 1,10,100 --seed 1 --csv ${R}_${v}_n.csv \
            || echo "$v n=$n failed"
    done
done
rm -f emc_v0 emc_tree_cap emc_shuffle_nocap emc_shuffle
