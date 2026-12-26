# Reproducing "Borrego Springs: small aftershocks"

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/34-borrego-springs-detection/. The raw data is not included: the first script downloads it again (2 GB, about 15 minutes), on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" matplotlib
   ```

2. Make an environment with EQcorrscan, which checks the detections:

   ```bash
   conda create -p "$PWD/eqcorrscan" -c conda-forge eqcorrscan=0.5.2
   export SEIS_EQCORRSCAN_PYTHON="$PWD/eqcorrscan/bin/python"
   ```

3. Run everything from this folder. It takes about an hour, 4 GB of memory and 7 GB on the disk:

   ```bash
   bash scripts/run_all.sh
   ```

   The detections of each way at each station, with their times, come out in `data/measured/detections/`; `scripts/events.py` makes events of them. They are not published, as many times of the published catalog could be read from them (`data/SOURCE.md`).

   A small run, to six hours after the mainshock: `HOURS=14 bash scripts/run_all.sh`. It writes over the results of the full one. For another sequence, change `scripts/case.py`, the names of the network's files in `scripts/02_prepare.py` and the hour in `scripts/40_oracles.py`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
