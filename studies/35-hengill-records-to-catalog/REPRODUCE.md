# Reproducing "Hengill: from records to a catalog"

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/35-hengill-records-to-catalog/. The raw data is not included: the first script downloads it again (4.3 GB; about an hour, as it asks slowly), on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit a219e1a8ab4a55d155a98b1d5be333e79ff5ba1f; installing seis from git needs a Rust toolchain). SeisBench with torch, and PyOcto, check the picks and the events:

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@a219e1a8ab4a55d155a98b1d5be333e79ff5ba1f" matplotlib pyocto==0.2.2
   pip install seisbench==0.13.0 torch --extra-index-url https://download.pytorch.org/whl/cpu
   ```

2. Build the original programs that check the rest with seis's `scripts/build_reference.sh` at the same commit (Hypoinverse, NonLinLoc, GrowClust, HypoDD, VELEST; it says what it needs), and name their folder:

   ```bash
   export SEIS_BIN_DIR=/path/to/build/reference/seis/bin
   ```

3. Run everything from this folder. It needs 5 GB of memory and 5 GB on the disk, and took half an hour after the downloads on 24 cores:

   ```bash
   bash scripts/run_all.sh
   ```

   The picks, the events and their places come out in `data/measured/`.

   A small run, two hours of the first day: `DAYS=2020-02-09 HOURS=7-9 bash scripts/run_all.sh`. It still downloads the records of the whole day (2.2 GB) and makes the velocity model from all its events; after the downloads it took 8 minutes. For another network or day, change `scripts/case.py`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
