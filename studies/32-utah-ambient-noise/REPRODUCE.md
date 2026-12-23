# Reproducing "Utah: phase velocities from noise"

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/32-utah-ambient-noise/. The raw data is not included: the first script downloads it again (0.8 GB, about half an hour), on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit 1e99bfe49926b8dd5e358d983ac52949eb7a425a; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@1e99bfe49926b8dd5e358d983ac52949eb7a425a" matplotlib
   ```

2. Build the programs of Computer Programs in Seismology that check the curves of the profiles, from the seis sources at the same commit, which vendor them (this needs CMake, Ninja, gfortran and a C compiler):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src checkout 1e99bfe49926b8dd5e358d983ac52949eb7a425a
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

3. Make an environment with SeisLib, which needs an older Python:

   ```bash
   uv venv --python 3.10 dispersion
   uv pip install --python dispersion seislib==1.2.1
   export SEIS_DISPERSION_PYTHON="$PWD/dispersion/bin/python"
   ```

4. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   seis's velocities of each pair come out in `data/measured/`: `velocities.csv` from the whole year, `shorter.csv` from the shorter stacks. They are not published, as with them the published velocities of single pairs could be worked out (`data/SOURCE.md`).

   A small run, from the records of the first month: `N_MONTHS=1 bash scripts/run_all.sh`. For another place, change `scripts/utah.py`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
