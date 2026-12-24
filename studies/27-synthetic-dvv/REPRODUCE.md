# Reproducing "Synthetic: a known velocity change (dv/v)"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/27-synthetic-dvv/. The scripts make all data.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit 73e0accf98300280db145df4ac0f8c1b4f865a05; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@73e0accf98300280db145df4ac0f8c1b4f865a05" matplotlib scipy
   ```

2. Build the original programs, SPECFEM2D and srfdis96, with the script of a seis checkout at the same commit (this needs CMake, Ninja, gfortran and a C compiler, and downloads SPECFEM2D, 200 MB):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src checkout 73e0accf98300280db145df4ac0f8c1b4f865a05
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

3. Make the Julia project with SeisDvv.jl, with Julia 1.10 (it downloads several GB):

   ```bash
   julia seis-src/src/seis/test/reference/dvv/setup.jl ~/seisdvv-project
   export SEIS_SEISDVV_PROJECT=~/seisdvv-project SEIS_JULIA="$(command -v julia)"
   ```

4. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   For your own ground, stations, change and noise, change `scripts/case.py` first, and remove `data/waves/` when the ground or the stations have changed. A small run: `DRAWS=4 DAYS=200 bash scripts/run_all.sh`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`).
