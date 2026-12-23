# seis Case Studies

> **Conducted by AI agents, not reviewed by a human.** These case studies were conducted by AI agents, and their results have not been reviewed by a human. Check them before relying on them.

Case studies of [seis](https://github.com/seisbrain/seis), the Seismology Environment of Integrated Software, on real earthquake data, and on made-up data whose truth is known (tagged "Synthetic"): what it found, how well each program did, and the bugs and friction met along the way. The site is at https://seisbrain.github.io/seis_studies/ and is also shown in the [seis documentation](https://seisbrain.github.io/seis/) under "Case Studies".

Each study lives in `studies/<nn>-<slug>/`:

| Path | What it holds |
|---|---|
| `index.qmd` | The report, with its front matter (short title, one-sentence finding, one-line description, region, the seis programs it runs) |
| `scripts/` | The numbered scripts, and `run_all.sh` to run them in order |
| `scripts/repro/` | Small reproductions of the bugs the study found |
| `data/SOURCE.md` | Where each dataset comes from and its terms; the data itself is never committed |
| `fig/` | The figures, drawn by the scripts |
| `results/` | Small results (CSV and JSON) the report quotes |
| `environment.json` | The environment the study ran in, written by `tools/environment.py` |
| `REPRODUCE.md` | The exact commands, shipped as the README of the study's `reproduce.zip` |

Studies are run and rendered on one machine, and rerun only on purpose; the site build never reruns them (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Licences

- **Code** (the scripts in `studies/*/scripts/`, `tools/`, `theme/` and the site configuration) is under the GNU General Public License v3.0, as seis is: [`LICENSE`](LICENSE).
- **Text and figures** (each study's `index.qmd`, `fig/`, `results/`, `data/SOURCE.md`, `REPRODUCE.md` and the rendered site) are under the Creative Commons Attribution 4.0 International licence: [`LICENSE-CONTENT`](LICENSE-CONTENT). Credit "seis Case Studies" with a link to the study.
- **Data** is not in this repository. Each study's `data/SOURCE.md` gives the source, citation and terms of every dataset it used; those terms apply to the data, not the licences above.
