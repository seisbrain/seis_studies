# Reproducing Northridge: HASH mechanisms

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/03-northridge-hash/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" \
       obspy==1.5.2 matplotlib==3.11.2
   ```

2. Build the original programs the study compares seis with, its oracles: HASH v1.2 through seis's `hash_seis` driver, and HASH's own sample drivers, diagnostic copies of them that print the uncertainties in full and, for `hash_driver3`, the first trial's rays, and more builds of `hash_seis`, which `scripts/40_build_hash_drivers.sh` compiles from `SEIS_SOURCE` with gfortran and perl, at -O3 and -O0: with HASH v1.2's own include files, which seis changes (larger takeoff tables and more picks per event, seis's `vendor/README.md`), and with seis's. They are built from the seis sources at the same commit, which vendor them. The `-O3` builds have that commit's flags for `hash_seis`, with its two per-file flags (`-fno-automatic` for `fmamp_subs.f`, `-finit-integer=1` for `uncert_subs.f`); the `-O0` builds do not have those two. Building needs CMake, Ninja, make, gfortran, perl and a C compiler, and fetching the data curl; HypoDD is not needed here:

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

   It writes `results/`, `fig/` and a new `environment.json`; the oracle steps stop with a message if the variables above are not set.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
