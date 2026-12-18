# Contributing

## Adding a study

1. Copy `studies/_template/` to `studies/<nn>-<slug>/`, with the next free two-digit number and a short slug (`03-ridgecrest`). Folders starting with `_` are not published.
2. Fill in the front matter of `index.qmd`: `title`, short and parallel to the others ("Place: subject", at most about 40 characters, as in "Northridge: HASH mechanisms"), `finding` (what the study finds, in one sentence), `description` (one sentence), `region` and `programs`. The landing page, `studies.json` and the seis documentation's "Case Studies" pages are made from it, so there is nothing else to list. The site numbers each study from its folder and opens every page with the warning that an AI agent conducted it and no human has reviewed it, then the finding (`tools/quarto/page-top.lua`; `tools/check_page_top.sh` checks them).
3. Write the fetch steps as numbered scripts, and record every source and its terms in `data/SOURCE.md`. Raw data stays in `data/`, which git ignores except `SOURCE.md`.
4. Run the study (see below), then write the report. Keep `{{< study-footer >}}` at the end: it draws the collapsed Environment and Reproduce sections.
5. Open a pull request. CI renders the site without running anything and fails if a page would need to execute code.

## Running a study

Studies are run and rendered on one machine, and rerun only on purpose (see below). The site build only publishes what that machine produced.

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

3. Draw every figure with `scripts/figures.py` from the template, for both themes and from the data it plots (see [Figures](#figures)). Studies 01–19, run before the template had it, draw with their own `scripts/plotstyle.py` to the same rules.

4. Write the report in `index.qmd` from `results/` and `fig/`. Quote numbers from the results files, or compute them in Python cells. A number with no results file behind it needs a script that writes one.

5. Render on the same machine and commit the frozen results:

   ```bash
   quarto render studies/<nn>-<slug>/index.qmd
   git add studies/<nn>-<slug> _freeze
   ```

   `execute: freeze: true` in `_quarto.yml` means a page with code cells is executed only here; `_freeze/` keeps its output, and the site build reuses it. A page without code cells needs no `_freeze/` entry.

6. Check what you commit: scripts (each starting with the two-line `SPDX-License-Identifier: GPL-3.0-only` header of the template's), fetch scripts that download every file the other scripts read, `data/SOURCE.md`, figures with their dark variants and data, small CSV and JSON results, `environment.json` and `REPRODUCE.md`. No raw data, no large intermediate files (git ignores everything in `results/` except CSV and JSON), and no paths or names from your machine in scripts or text.

A study is not rerun to keep it current. Rerun it only on purpose: a later run on a newer seis is a new run of the same study, so replace its results, figures, report and environment together, in one pull request.

### Figures

The site shows each figure in the reader's theme, standalone and in the seis documentation, and on phones at a size that keeps its labels readable. `scripts/figures.py` in the template does the drawing: `save_figure(name, draw, data)` calls `draw(data, theme)` once per theme, checks both figures, and only then writes the data and the two images.

- **Both themes.** It writes `fig/<name>.png` for the light theme and `fig/<name>.dark.png` for the dark one, each on the page's background. In `index.qmd` name the light one and give the figure a label, `{#fig-<name>}` (the render stops on an unlabelled figure with a dark variant); the site swaps in the dark one and links the figure to its full-size file. CI (`tools/check_figures.sh`) fails on a figure without its dark variant, unless `tools/light-only-figures.txt` lists it with the reason.
- **Program colours.** `colour("hypoinverse", theme)` gives each program the colour the seis documentation uses (`docs/assets/programs.css` in seis). Use them whenever a figure compares programs, with different markers or line styles too, so colour is never the only cue. Check that a colour scale's ends stay visible on the dark background.
- **Readable on a phone.** At most 8 inches wide at 150 dpi, and no text under 10 pt: `save_figure` refuses anything wider or smaller. On a phone the site shows a figure at half its pixel width, where 10 pt is about 10 px, in a box that scrolls sideways, with a fading edge and a line under the figure saying so (`theme/figures.html`). Stack or split panels rather than widening a figure.
- **The data beside it.** The data goes to `fig/<name>.csv` (or `fig/<name>.<table>.csv` for a dict of tables, or `fig/<name>.json` where the data are not tables, as in 01, 02 and 17), and both variants are drawn from those files, so `draw` cannot depend on anything else. A presentation fix then redraws from the committed CSV without the raw data: `draw_figure(name, draw)`, or `--redraw` in the template's script. Keep the files small: plot summaries and subsets, not whole raw tables.
- **Alt text.** `fig-alt` says what the figure shows to a reader who cannot see it: the kind of plot, its panels and the pattern that matters, in a sentence or two. The caption says what to read from it.

## The site

The site is a Quarto website (`_quarto.yml`). Locally:

```bash
quarto preview                        # serves the site; studies are not executed
tools/build_reproduce.sh _site        # after `quarto render`: builds each reproduce.zip
python -m unittest discover -s tools  # tests of tools/environment.py
bash tools/test_check_figures.sh      # and of the CI checks
bash tools/test_check_frozen.sh
bash tools/test_check_page_top.sh
tools/check_page_top.sh _site         # after `quarto render`: the AI warning, findings and numbers
CHROME=... tools/check_theme_hook.sh  # after `quarto render`: the seis docs can set a study's theme
```

`.github/workflows/pages.yaml` renders the site on every pull request and publishes it to GitHub Pages from `main`. It installs no Python: `tools/check_frozen.sh` fails first if a page with code cells has no frozen results, `tools/check_figures.sh` if a figure has no dark variant, and the render fails if Quarto tries to execute anything. A filter (`tools/quarto/figures.lua`) links each figure to its file and swaps in its dark variant. A post-render script (`tools/quarto/studies-json.lua`) writes `studies.json`, which the seis documentation reads to make its "Case Studies" pages. A filter (`tools/quarto/page-top.lua`) numbers each study's title and opens every page with the AI warning, then the study's finding; `tools/check_page_top.sh` checks them after the render. When embedded there, a study page hides its navbar and title (`theme/embed.html`, `theme/common.scss`), and its AI warning once the seis page has called `seisStudyTheme`, if the seis page shows the same warning above it (a warning callout saying "not reviewed by a human"); the seis page sets its height and its theme, through `seisStudyTheme` in `theme/embed.html`, which does not store the theme, so the studies site keeps opening in its reader's own. `seisStudyTheme` calls a function internal to Quarto's page script, so after the render CI checks it in headless Chrome (`tools/check_theme_hook.sh`); after a Quarto upgrade that fails it, update `theme/embed.html`.
