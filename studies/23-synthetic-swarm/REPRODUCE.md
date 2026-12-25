# Reproducing "Synthetic: events that triggers miss"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/23-synthetic-swarm/. The scripts make all data.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" matplotlib pyproj scipy pyocto==0.2.2 pyrocko==2026.11.20 filterpicker==1.1.0
   ```

2. Build the original programs, from the seis sources at the same commit, which vendor them or say where to get them (this needs CMake, Ninja, gfortran and a C compiler):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src checkout e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   export SEIS_SOURCE="$PWD/seis-src"
   ```

   QSEIS makes the waves and hspec96 checks them; Hypoinverse and HypoDD are oracles. From `SEIS_SOURCE`, `scripts/39_build_hyp2000_double.sh` builds a second Hypoinverse, in double precision, to see which differences the original's precision makes.

3. Make an environment of its own for each of these programs, and give the path of its Python:

   | Variable | Program |
   |---|---|
   | `SEIS_ETAS_PYTHON` | etas 4.1.0 (makes the times and magnitudes) |
   | `SEIS_EQCORRSCAN_PYTHON` | EQcorrscan 0.5.2 |
   | `SEIS_SEISMOSTATS_PYTHON` | SeismoStats 1.0.1 |
   | `SEIS_FAULT_IMAGING_PYTHON` | hypo_fault_imaging 0.1.1, whose release is the folder `hypo_fault_imaging-0.1.1` beside `bin` |
   | `SEIS_FAULTNVC_PYTHON` | FaultNVC 0.2.0, whose release is the folder `FaultNVC_v0.2.0` beside `bin` |

   Only the first is needed for the study itself; the others are for `scripts/40_oracles.py`.

4. Run everything from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   This takes some 45 minutes, 15 to 20 of them for the comparisons with the original programs, 5 GB of memory and 3 GB of disk. A small run: `DRAWS=1 bash scripts/run_all.sh`. The records go to `data/`, or to another folder that the variable `WORK` names. For your own stations, noise and faults, change `scripts/case.py` first.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`).
