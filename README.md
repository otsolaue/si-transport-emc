# si-transport-emc

- `code/` holds all code to be ran on Roihu
- `output/` holds outputs from Roihu (not synced via git)
- `results/` holds outputs we want to keep (synced via git)
- two helper bash scripts:
  - `push-code.sh` for pushing code to remote
  - `pull-output.sh` for pulling code outputs (files prefixed with `emc_`, and filetypes `.csv` and `.png`)
  - `.env` file needed, see `.env.example`
