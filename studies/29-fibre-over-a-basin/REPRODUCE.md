# Reproducing "Synthetic: a fibre cable over a basin with topography"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/29-fibre-over-a-basin/. The scripts make all data.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit 1e99bfe49926b8dd5e358d983ac52949eb7a425a; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@1e99bfe49926b8dd5e358d983ac52949eb7a425a" matplotlib scipy
   ```

2. Build the original programs, SPECFEM2D among them, from the seis sources at the same commit (this needs CMake, Ninja, gfortran and a C compiler, and downloads SPECFEM2D):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src checkout 1e99bfe49926b8dd5e358d983ac52949eb7a425a
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

3. Run everything from this folder (some 50 hours of one core, nearly all of it the simulations, so about 8 hours on eight; the last ones run alone. 8 GB of memory and 1 GB of disk):

   ```bash
   WORKERS=8 bash scripts/run_all.sh
   ```

   For your own ground, cable and noise, change `scripts/case.py` first. Simulations that are done are kept in `data/motion/`, and made anew only when the ground, the sources or the mesh change: with other noise the study takes minutes.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`).
