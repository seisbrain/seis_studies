# Reproducing "Synthetic: continuous records to a catalog"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/25-continuous-records/. The scripts make all data but the real records that set the strength of the scattered waves, which they download (`data/SOURCE.md`).

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain; SeisBench runs on the CPU build of PyTorch):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" "seisbench==0.13.0" "filterpicker==1.1.0" "pyocto==0.2.2" matplotlib pyproj
   ```

   SeisBench, FilterPicker and PyOcto are only needed for the comparisons (`scripts/40_oracles.py`). seis and SeisBench download the weights of PhaseNet and EQTransformer on first use.

2. Build the original programs, from the seis sources at the same commit, which vendor them (this needs CMake, Ninja, make, gfortran and a C compiler). hspec96 makes the seismograms; REAL and Hypoinverse are for the comparisons:

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src checkout e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

3. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   For your own network, change `scripts/case.py` and delete `data/basis.npz` first. A small run: `DRAWS=1 bash scripts/run_all.sh`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
