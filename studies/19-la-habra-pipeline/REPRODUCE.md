# Reproducing La Habra: raw records to a catalog

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/19-la-habra-pipeline/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain; SeisBench runs on the CPU build of PyTorch):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
   pip install "seis[io,seisbench,obspy] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" "seisbench==0.13.0" "pyocto==0.2.2" "sourcespec==1.8" obspy==1.5.2 scipy==1.18.1 matplotlib==3.11.2
   ```

   SeisBench is the oracle of the picks (both picking scripts use the batch size of its model; an earlier version of the study set 128), PyOcto 0.2.2, the version seis's Octo ports, the oracle of the association, ObsPy the oracle of the response removal and the Wood–Anderson records, and SourceSpec 1.8 the oracle of the local magnitudes and the moment magnitude. seis's cross-correlation delays have no original program; `scripts/46_oracle_delays.py` checks every delay the relocation uses against ObsPy's `correlate_template`.

2. Build the original programs the study compares seis's location, relocation and mechanisms with, their oracles: Hypoinverse 1.41, GrowClust and HASH v1.2, built from the seis sources at the same commit, which vendor them (this needs CMake, Ninja, make, gfortran, perl and a C compiler; HypoDD is not needed here). `scripts/41_build_hyp2000.sh`, which `scripts/run_all.sh` runs, rebuilds Hypoinverse from `SEIS_SOURCE` with room for the study's 61-layer model (the original holds 20). The rebuild changes one line of `vendor/hypoinverse/source/common.inc`, `PARAMETER (NLYR=20,LH=36)` to `PARAMETER (NLYR=64,LH=36)`, and nothing else; the script checks that only that line differs and builds the sources with gfortran and the flags of seis's build (`-O3 -std=legacy -fallow-argument-mismatch`) into `build/hypoinverse/nlyr64/hyp2000`, and the unchanged sources the same way into `build/hypoinverse/nlyr20/hyp2000`. `scripts/43_oracle_catalog.py` then checks that each run uses the build it names and that both builds and seis's own write byte-identical archives on the model cut to its top 20 layers; `rebuild_check` in `results/oracle_catalog.json` records the SHA-256 of the three binaries and of that archive, and the compiler (`gfortran --version`, or `$FC`). Another compiler can give other binaries and other hashes. `scripts/42_build_growclust_f64.sh` builds an experiment, not an oracle: the original GrowClust with every real in double precision, from the same sources, into `build/growclust_f64/`.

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

   It writes `results/`, `fig/` and a new `environment.json`; the oracle steps stop with a message if the variables above are not set or PyOcto or SourceSpec is missing.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
