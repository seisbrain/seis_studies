# Reproducing "Synthetic: two close faults, relocated"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/21-two-close-faults/. The scripts make all data.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit 7b33ba50f331f06ae796c0f90014bcf1226708f7; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@7b33ba50f331f06ae796c0f90014bcf1226708f7" matplotlib ttcrpy==1.6.0 pyproj
   ```

2. Build the original programs the study compares seis with, GrowClust and `hypoDD` of HypoDD 2.1b, from the seis sources at the same commit. seis vendors GrowClust. It does not vendor HypoDD, which carries no licence: the script downloads its source from the upstream repository and compiles it for local use only. Do not redistribute the binaries. The build output is kept out of view, since compiler messages quote source lines (this needs CMake, Ninja, gfortran and a C compiler):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src checkout 7b33ba50f331f06ae796c0f90014bcf1226708f7
   SEIS_HYPODD=ON bash seis-src/scripts/build_reference.sh > /dev/null 2>&1 || echo "the reference build failed"
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   export SEIS_SOURCE="$PWD/seis-src"
   ```

   `scripts/run_all.sh` also builds GrowClust in double precision from `SEIS_SOURCE` (this needs Perl).

3. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   For your own network, change `scripts/case.py` first. A small run: `EVENTS=15 DRAWS=2 bash scripts/run_all.sh`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`).
