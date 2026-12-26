# Reproducing "Synthetic: a fibre cable over a basin with topography"

These are the scripts and the environment record of the case study at https://seisbrain.github.io/seis_studies/studies/29-fibre-over-a-basin/. The scripts make all data.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c; installing seis from git needs a Rust toolchain):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install "seis[io,obspy] @ git+https://github.com/seisbrain/seis@e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c" \
     numpy==2.5.5 scipy==1.18.1 pandas==3.1.2 pyarrow==27.0.0 xarray==2026.12.0 obspy==1.5.2 matplotlib==3.11.2
   ```

2. Build the original programs, SPECFEM2D among them, from the seis sources at the same commit (this needs CMake, Ninja, gfortran and a C compiler, and downloads SPECFEM2D):

   ```bash
   git clone https://github.com/seisbrain/seis seis-src
   git -C seis-src fetch -q origin e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   git -C seis-src checkout e56d6aa25de9b6725c4e35d1dd1af82d54c34d0c
   SEIS_HYPODD=OFF bash seis-src/scripts/build_reference.sh
   export SEIS_BIN_DIR="$PWD/seis-src/build/reference/seis/bin"
   ```

3. Run everything from this folder (estimates: 8 GB of memory are enough, and 1 GB of disk):

   ```bash
   WORKERS=8 bash scripts/run_all.sh
   ```

   For your own ground, cable and noise, change `scripts/case.py` first. Simulations that are done are kept in `data/motion/`, and made anew only when the ground, the sources or the mesh change.

   The simulations took 54 hours of one core in all, on a busy machine with eight at a time (`WORKERS` sets how many); the longest one took 8 hours. The rest takes some 25 minutes on four cores, most of it for the simulations of the last two scripts. These times are estimates for another computer; they were read off the runs and are in no results file.

**Which step ran on which commit.** All steps ran on the commit above, but for the 41 simulations of `scripts/01_simulate.py`. These were made on 9f98cb330c9e5a9d6d6b134098fea670797e4a64, a commit shortly before it, and kept. Between the two commits only files of Hypoinverse changed: its reading of input files, its tests and its documentation. On the commit above `scripts/01_simulate.py` builds the mesh of every simulation again, and keeps a run only if the source, the number of time steps and the sizes and sums of the mesh are those it was made from. `scripts/41_repeat.py` makes two again there, in a temporary folder: the blow at 2,075 m over flat rock by the original SPECFEM2D, and the same blow over the hill by seis. They are equal bit for bit to those kept (`results/repeated_simulations.csv`, with hashes of all that a file holds but the time the run took). The other 39 were not repeated on it.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`).
