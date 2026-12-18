# Reproduce: PhaseNet, Octo and Hypoinverse in one busy Ridgecrest hour

These are the scripts, data sources and environment record of the case study at https://seisbrain.github.io/seis_studies/studies/14-ridgecrest-phasenet-catalog/. The raw data is not included: the fetch scripts download it again, on the terms given in `data/SOURCE.md`.

1. Make a Python environment with the versions in `environment.json` (here Python 3.14 and seis at commit bbe14a08591c0b98bf95f18a02dc7ee951f35109; installing seis from git needs a Rust toolchain; SeisBench runs on the CPU build of PyTorch):

   ```bash
   python3.14 -m venv .venv
   . .venv/bin/activate
   pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
   pip install "seis[io,seisbench] @ git+https://github.com/seisbrain/seis@bbe14a08591c0b98bf95f18a02dc7ee951f35109" "seisbench==0.13.0" matplotlib
   ```

2. Run everything, from fetching the data to the figures, from this folder:

   ```bash
   bash scripts/run_all.sh
   ```

   It writes `results/`, `fig/` and a new `environment.json`.

## Licences

The scripts are under the GNU General Public License v3.0 only (`LICENSE`); the text, figures and results are under Creative Commons Attribution 4.0 (`LICENSE-CONTENT`). The data keep the terms of their sources, listed in `data/SOURCE.md`.
