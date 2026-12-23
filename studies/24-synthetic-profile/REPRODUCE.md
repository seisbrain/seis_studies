# Reproducing "Synthetic: a velocity profile from noise and from shots"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/24-synthetic-profile/. The scripts make all data.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit 8b45522c191b24295ecdd9acae21d8bec920b3eb; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@8b45522c191b24295ecdd9acae21d8bec920b3eb" matplotlib scipy
   ```

2. Build the original programs, which also make the records, from the seis sources at the same commit, which vendor them (this needs CMake, Ninja, gfortran and a C compiler):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src checkout 8b45522c191b24295ecdd9acae21d8bec920b3eb
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

3. Make an environment with the other packages, which need an older Python:

   ```bash
   uv venv --python 3.10 dispersion
   uv pip install --python dispersion swprocess==0.3.0 noisepy-seis==0.9.93
   export SEIS_DISPERSION_PYTHON="$PWD/dispersion/bin/python"
   ```

4. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   For your own ground, line and noise, change `scripts/case.py` first. A small run: `DRAWS=2 HOURS=3 bash scripts/run_all.sh`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`).
