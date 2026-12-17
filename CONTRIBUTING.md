# Contributing

## Adding a study

1. Copy `studies/_template/` to `studies/<nn>-<slug>/`, with the next free two-digit number and a short slug (`03-ridgecrest`). Folders starting with `_` are not published.
2. Fill in the front matter of `index.qmd`: `title`, `description` (one sentence), `region` and `programs`. The landing page, `studies.json` and the seis documentation's "Case studies" pages are made from it, so there is nothing else to list.
3. Write the fetch steps as numbered scripts, and record every source and its terms in `data/SOURCE.md`. Raw data stays in `data/`, which git ignores except `SOURCE.md`.
4. Run the study (see below), then write the report. Keep `{{< study-footer >}}` at the end: it draws the collapsed Environment and Reproduce sections.
5. Open a pull request. CI renders the site without running anything and fails if a page would need to execute code.

## Running a study

Studies are run and rendered on one machine, once. The site build only publishes what that machine produced.

1. Make a fresh environment with the seis version under test, and note its commit if it is not installed from git:

   ```bash
   python3.14 -m venv .venv && . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@<commit>" matplotlib
   ```

2. Run the whole study from its folder, in the foreground:

   ```bash
   cd studies/<nn>-<slug>
   bash scripts/run_all.sh
   ```

   `run_all.sh` ends with `tools/environment.py`, which writes `environment.json`: seis version and commit, Python, the key packages, reference programs (`--program NAME=VERSION`), CPU, cores, RAM, GPU, operating system, run date and run time. It refuses to write anything that identifies the machine or its user (user and host names, home and temporary paths, file URLs, e-mail addresses, network and MAC addresses, kernel build strings), also in `--note`. If seis was not installed from git, pass `--seis-commit <commit>` in `run_all.sh`.
   Python always runs with `-I`: downloaded data is untrusted, and `-I` keeps Python from importing anything that sits beside it.

3. Write the report in `index.qmd` from `results/` and `fig/`. Quote numbers from the results files, or compute them in Python cells. A number with no results file behind it needs a script that writes one.

4. Render on the same machine and commit the frozen results:

   ```bash
   quarto render studies/<nn>-<slug>/index.qmd
   git add studies/<nn>-<slug> _freeze
   ```

   `execute: freeze: true` in `_quarto.yml` means a page with code cells is executed only here; `_freeze/` keeps its output, and the site build reuses it. A page without code cells needs no `_freeze/` entry.

5. Check what you commit: scripts (each starting with the two-line `SPDX-License-Identifier: GPL-3.0-only` header of the template's), fetch scripts that download every file the other scripts read, `data/SOURCE.md`, figures, small CSV and JSON results, `environment.json` and `REPRODUCE.md`. No raw data, no large intermediate files (git ignores everything in `results/` except CSV and JSON), and no paths or names from your machine in scripts or text.

A study is not rerun to update it. A later run on a newer seis is a new run of the same study: replace its results, figures, report and environment together, in one pull request.

## The site

The site is a Quarto website (`_quarto.yml`). Locally:

```bash
quarto preview                        # serves the site; studies are not executed
tools/build_reproduce.sh _site        # after `quarto render`: builds each reproduce.zip
python -m unittest discover -s tools  # tests of tools/environment.py
```

`.github/workflows/pages.yaml` renders the site on every pull request and publishes it to GitHub Pages from `main`. It installs no Python: `tools/check_frozen.sh` fails first if a page with code cells has no frozen results, and the render fails if Quarto tries to execute anything. A post-render script (`tools/quarto/studies-json.lua`) writes `studies.json`, which the seis documentation reads to make its "Case studies" pages. When embedded there, a study page hides its navbar and title (`theme/embed.html`, `theme/common.scss`); the seis page sets its height and theme.
