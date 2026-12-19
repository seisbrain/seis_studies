# Reproducing Northridge: HASH mechanisms

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/03-northridge-hash/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit bbe14a08591c0b98bf95f18a02dc7ee951f35109; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@bbe14a08591c0b98bf95f18a02dc7ee951f35109" matplotlib
   ```

2. Build the original programs the study compares seis with, its oracles: HASH v1.2 through seis's `hash_seis` driver, and HASH's own sample drivers, a diagnostic copy of `hash_driver3` that prints its first trial's rays, and more builds of `hash_seis`, which `scripts/40_build_hash_drivers.sh` compiles from `SEIS_SOURCE` with gfortran and perl, at -O3 and -O0: with HASH v1.2's own include files, which seis changes (larger takeoff tables and more picks per event, seis's `vendor/README.md`), and with seis's. They are built from the seis sources at the same commit, which vendor them, with that commit's flags: `-O3` (and `-O0`), `-std=legacy -fallow-argument-mismatch`, statically linked runtime. They do not have the two per-file flags seis PR #47 added to `vendor/hash/CMakeLists.txt` later (`-fno-automatic` for `fmamp_subs.f`, `-finit-integer=1` for `uncert_subs.f`). The script also builds the sample drivers and `hash_seis` with those flags at `-O3` (`build/hash/v1.2/O3-flags`), and `scripts/41_oracle_hash.py` checks them against the builds without the flags (`pr47_flags` in `results/oracle_tolerances.json`; all the same with gfortran 15.3.0). The sample drivers are checked on every run's files with one trial and with 30, for the same standard output, solutions and acceptable planes. `hash_seis` is checked on the drivers' geometry in double and in single precision with 30 trials, in the four runs of examples 2 and 3, for byte-identical output files and standard output. Building needs CMake, Ninja, gfortran, perl and a C compiler; HypoDD is not needed here:

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src fetch -q origin bbe14a08591c0b98bf95f18a02dc7ee951f35109
   git -C seis-src checkout bbe14a08591c0b98bf95f18a02dc7ee951f35109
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
