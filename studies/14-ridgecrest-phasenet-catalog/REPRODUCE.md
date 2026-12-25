# Reproducing Ridgecrest: a PhaseNet catalog

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/14-ridgecrest-phasenet-catalog/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain; SeisBench runs on the CPU build of PyTorch):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
   pip install "seis[io,obspy,seisbench] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" "seisbench==0.13.0" "pyocto==0.2.2" matplotlib
   ```

   SeisBench is the oracle of the picks and PyOcto 0.2.2, the version seis's Octo ports, the oracle of the association.

2. Build the original program the study compares seis's location with, its oracle: Hypoinverse 1.41, built from the seis sources at the same commit, which vendor it (this needs CMake, Ninja, gfortran, perl and a C compiler; HypoDD is not needed here). `scripts/41_build_hyp2000.sh`, which `scripts/run_all.sh` runs, rebuilds it from `SEIS_SOURCE` with room for the study's 61-layer model (the original holds 20). The rebuild changes one line of `vendor/hypoinverse/source/common.inc`, `PARAMETER (NLYR=20,LH=36)` to `PARAMETER (NLYR=64,LH=36)`, and nothing else; the script checks that only that line differs and builds the sources with gfortran and the flags of seis's build (`-O3 -std=legacy -fallow-argument-mismatch`) into `build/hypoinverse/nlyr64/hyp2000`, and the unchanged sources the same way into `build/hypoinverse/nlyr20/hyp2000`. `scripts/42_oracle_catalog.py` then checks that each run uses the build it names (not the package's own `bin`, which seis's wrapper also searches) and that both builds and seis's own write byte-identical archives on the model cut to its top 20 layers. The script also builds the 64-layer program in double precision and with longer angle constants (`-freal-4-real-8`, `build/hypoinverse/double/hyp2000`), an experiment that shows which differences the original's precision makes. `rebuild_check` in `results/oracle_location.json` records the SHA-256 of the three binaries and of that archive, and the compiler (`gfortran --version`, or `$FC`): the study ran with GNU Fortran 15.3.0 (conda-forge), and two builds of `41_build_hyp2000.sh` in the same folder gave the same binaries. Another folder or compiler can give other binaries and other hashes.

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src fetch -q origin e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   git -C seis-src checkout e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin" SEIS_SOURCE="$PWD/seis-src"
   ```

3. Run everything, from fetching the data to the figures, from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`. The whole run took two minutes, with the data already on disk; the oracle steps stop with a message if the variables above are not set or PyOcto is missing.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
