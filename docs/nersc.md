# Running on NERSC Perlmutter (Slurm)

Only relevant on a Slurm cluster. The toolkit itself has no job scripts; applications keep
their own `sbatch` files. This page lists what such scripts and interactive work need.

## Login nodes

Login nodes are shared. Allowed there: single-threaded work (`OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`) of up to about 20 min, one such process at a time,
a few GB of memory. That covers test files, the full suite (~12 min), `pytest -m 'not slow'`
(~5 min), `scripts/smoke.py`, `ruff` and config validation.

Everything else goes to a compute node: longer runs, multi-threaded work, training on real data,
large GP fits. Interactive: `salloc --account=<project> --constraint=cpu --qos=interactive
--time=01:00:00 --nodes=1`; batch: see the queue rule below.

## CPU jobs (`train`, `predict`, `mfgp`, `binomial`)

```bash
#SBATCH --account=<project>
#SBATCH --constraint=cpu
#SBATCH --qos=shared         # billed for the CPUs asked; debug/regular bill the whole node
#SBATCH --time=00:15:00
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=32

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun --cpu-bind=none .venv/bin/python -u -m core.surrogates train CONFIG.yaml
```

- Queue: `debug` and `regular` allocate and bill whole nodes (256 CPUs, also for a 32-CPU job);
  `shared` bills only the CPUs asked (8x less for 32 CPUs), at most 48 h and one node, ~1.9 GB
  memory per CPU. Per job: <= 10 min → `debug`; longer → `shared` if `sbatch --test-only`
  estimates its start within 4 h, else `debug` (<= 30 min) or `regular`. Jobs that fill whole
  nodes use `regular`.
- Large GP fits may use more BLAS threads (e.g. 32); training uses `training_threads` Torch
  threads (default 1; 16 = one per core of a 32-CPU job).
- Give only the slow stage a long `--time`: a pending job's limit can be lowered with
  `scontrol update`, but usually not raised.
- Chain stages with `--dependency=afterok:JOBID` (train → predict → mfgp).

## GPU jobs (`stream`, `training.device: cuda`)

The `.venv` Torch is CPU-only, so GPU jobs use the NERSC PyTorch module with this repository
on `PYTHONPATH`:

```bash
#SBATCH --constraint=gpu
#SBATCH --gpus-per-node=1 --ntasks-per-node=1

module load pytorch
export PYTHONPATH="/path/to/resum${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4     # data-loader threads per rank
srun --cpu-bind=none python -u -m core.surrogates stream CONFIG.yaml
# several GPUs: srun --cpu-bind=none torchrun --standalone --nproc-per-node=4 -m core.surrogates stream CONFIG.yaml
```

## Accounting

`compute.json` records the Slurm job id, allocated cores and GPUs and `core_hours`
(wall time × allocated physical cores), so runs can be compared by cost.
