# Reproducing Borrego Springs: automatic first motions

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/15-borrego-springs-polarities/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit a7a89439b874649913c50de03e79bcd06cae4691; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@a7a89439b874649913c50de03e79bcd06cae4691" matplotlib
   ```

2. Build the original program the study compares seis with, its oracle: HASH v1.2 through seis's `hash_seis` driver, built from the seis sources at the same commit, which vendor it (this needs CMake, Ninja, gfortran and a C compiler; HypoDD is not needed here). The polarities have no oracle; `scripts/41_polarity_check.py` evaluates their equations with NumPy, SciPy and ObsPy, which seis installs.

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src fetch -q origin a7a89439b874649913c50de03e79bcd06cae4691
   git -C seis-src checkout a7a89439b874649913c50de03e79bcd06cae4691
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

3. Run everything, from fetching the data to the figures, from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   Allow about an hour, most of it for HASH's 288 realizations of the default runs. It writes `results/`, `fig/` and a new `environment.json`; the oracle step stops with a message if `SEIS_BIN_DIR` is not set.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
