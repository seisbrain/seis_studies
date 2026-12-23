# Reproducing "Hornsby Bend: geophones and fibre cables"

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/31-hornsby-bend-surface-waves/. The raw data is not included: the fetch script downloads it again (368 MB), on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit 1e99bfe49926b8dd5e358d983ac52949eb7a425a; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@1e99bfe49926b8dd5e358d983ac52949eb7a425a" matplotlib
   ```

2. Build the original programs from the seis sources at the same commit, which vendor them (this needs CMake, Ninja, gfortran and a C compiler). The study uses `srfdis96`:

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src checkout 1e99bfe49926b8dd5e358d983ac52949eb7a425a
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

3. Make an environment with swprocess, which needs an older Python:

   ```bash
   uv venv --python 3.10 dispersion
   uv pip install --python dispersion swprocess==0.3.0
   export SEIS_DISPERSION_PYTHON="$PWD/dispersion/bin/python"
   ```

4. Run everything, from fetching the data to the figures, from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`. A small run with the hammer alone: `SOURCES=hammer_p bash scripts/run_all.sh`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
