#!/bin/bash --login
#SBATCH --job-name=si-emc-validate
#SBATCH --account=project_2021566 # gpu programming project id
#SBATCH --partition=gputest
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=00:15:00
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes
#SBATCH --output=emc_%j.out

# Validate the current code. The job's exit code is the validator's: 0 = no check failed.
#   sbatch validate.sh [FIRST_SEED] [validate.py options]
#   sbatch validate.sh 1 --write-baseline ref/baseline_v0.csv    # create the baseline
#   sbatch validate.sh 101                                       # check against it

FIRST=${1:-1}; shift
FIELDS=1,2,5,10,20,30,50,100
mkdir -p results
CSV=results/validate_$SLURM_JOB_ID.csv
TMP=$(mktemp -d)

module load gcc/15.2.0 cuda/13.0.2
make -B emc cpu || exit 1            # -B: always rebuild, so we never validate an old binary

# GPU: 5 seeds, 1M electrons
for s in $(seq $FIRST $((FIRST + 4))); do
    srun ./emc --n 1000000 --cpu 0 --fields $FIELDS --seed $s --csv $CSV || exit 1
done

# CPU reference: 20 seeds, 20k electrons, in parallel on the 72 cores, one file each
pids=()
for s in $(seq $FIRST $((FIRST + 19))); do
    ./emc_cpu --cpu 20000 --fields $FIELDS --seed $s --csv $TMP/cpu_$s.csv > /dev/null &
    pids+=($!)
done
for p in "${pids[@]}"; do wait $p || { echo "CPU reference failed"; exit 1; }; done
for f in $TMP/cpu_*.csv; do tail -n +2 $f >> $CSV; done
rm -r $TMP

module load python-data
python3 validate.py $CSV "$@" | tee results/validate_$SLURM_JOB_ID.txt
exit ${PIPESTATUS[0]}
