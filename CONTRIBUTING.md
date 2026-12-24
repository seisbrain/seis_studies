# Contributing

## Adding a study

1. Copy `studies/_template/` to `studies/<nn>-<slug>/`, with the next free two-digit number and a short slug (`03-ridgecrest`). Folders starting with `_` are not published.
2. Fill in the front matter of `index.qmd`: `title`, short and parallel to the others ("Place: subject", at most about 40 characters, as in "Northridge: HASH mechanisms"), `finding` (what the study finds, in one sentence), `description` (one sentence), `region` and `programs`. The landing page, `studies.json` and the seis documentation's "Case Studies" pages are made from it, so there is nothing else to list. The site numbers each study from its folder and opens every page with the warning that an AI agent conducted it and no human has reviewed it, then the finding (`tools/quarto/page-top.lua`; `tools/check_page_top.sh` checks them).
3. Write the fetch steps as numbered scripts, and record every source and its terms in `data/SOURCE.md`. Raw data stays in `data/`, which git ignores except `SOURCE.md`.
4. Run the study (see below), then write the report. Keep `{{< study-footer >}}` at the end: it draws the collapsed Environment and Reproduce sections.
5. Compare every result with the original program, the oracle (see [Oracles](#oracles)).
6. Open a pull request. CI renders the site without running anything and fails if a page would need to execute code.

Where a study's results bear on the choice of a program, also update [`which-program.qmd`](which-program.qmd), the page that gathers them. It is no study: it has no number, no scripts and no numbers of its own, and carries the AI warning in its text. When a study is rerun, check the numbers that the page takes from it.

## Running a study

Studies are run and rendered on one machine, and rerun only on purpose (see below). The site build only publishes what that machine produced.

1. Make a fresh environment with the seis version under test, and note its commit if it is not installed from git:

   ```bash
   python3.14 -m venv .venv && . .venv/bin/activate
   pip install "seis[io] @ git+https://github.com/seisbrain/seis@<commit>" matplotlib
   ```

2. Build the oracles the study compares seis with, as its `REPRODUCE.md` says (see [Oracles](#oracles)): usually seis's `scripts/build_reference.sh` at the same commit, then `SEIS_BIN_DIR` and, for a study that compiles its own builds, `SEIS_SOURCE`. Then run the whole study from its folder, in the foreground:

   ```bash
   cd studies/<nn>-<slug>
   bash scripts/run_all.sh
   ```

   `run_all.sh` ends with `tools/environment.py`, which writes `environment.json`: seis version and commit, Python, the key packages, reference programs (`--program NAME=VERSION`), CPU, cores, RAM, GPU, operating system, run date and run time. It refuses to write anything that identifies the machine or its user (user and host names, home and temporary paths, file URLs, e-mail addresses, network and MAC addresses, kernel build strings), also in `--note`. If seis was not installed from git, pass `--seis-commit <commit>` in `run_all.sh`.
   Python always runs with `-I`: downloaded data is untrusted, and `-I` keeps Python from importing anything that sits beside it.
   To confirm that a study reproduces on its own seis commit, run `CHECK_COMMITTED=1 bash scripts/run_all.sh`: it then also runs `tools/check_committed.py`, which fails unless every file under `results/` and every CSV under `fig/` is as committed at `HEAD` (staged or not), no file there is new, and something under `results/` is committed. The figures' PNGs are not compared. If a seis step records wall-clock times, add `--timed FILE:PATH` for each to that line of `run_all.sh`, for example `--timed summary.json:*.seconds` (keys from the top of a JSON file under `results/`, joined by dots, `*` for every key or item; for a CSV file under `results/`, a column name, `*` for any characters, as in `--timed timing.csv:total_*`, whose values must be finite numbers; a JSON path must name values, not an object or a list, which keep their places and types): only the values at those paths are left out, and JSON is compared with its types. If a seis step gives records random identifiers (a uuid4) or stamps them with the wall-clock time, add `--random FILE:COLUMN` for each such column of a CSV file under `results/` (`*` for any characters), for example `--random picks.csv:resource_id`: only the uuid or the time in each value may then change (the text around it is compared, and a value without one is refused), and the values must keep their links, so across every file listed for a column of that name each committed value becomes one new value, no two become the same one, and empty cells stay empty. Leave it off for a study's first run and for a rerun on a newer seis.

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
- **Program tags.** `programs` lists the seis programs the study runs, by the names of the cards on the seis front page, in their order: `programs: ["Locate · Hypoinverse", "Relocate · GrowClust", "Mechanisms · HASH"]`. The names are in [`tools/quarto/programs.json`](tools/quarto/programs.json), each with its guide in the seis documentation, and only there: a new card on the front page is added to that list. The tags are on the study's page, under the finding, on its card, and in `studies.json`. Polarities count as "Pick · Classic pickers", filtering and cutting records as "Process · Waveforms". Programs run only for comparison (ObsPy, PyOcto, SourceSpec) are not tags: the oracle callouts name them. `tools/check_programs.sh` (CI) checks the names and the tags.
- **Synthetic studies.** A study with made-up data has `synthetic: true` in its front matter and "Synthetic: " before its title. It gets the tag "Synthetic" before those of the programs, and `studies.json` says so. Compare with the truth through `scripts/synthetic.py` from the template, so that all of them say the same: median and worst tenth by group, bias apart from scatter, the share inside the stated errors with its range over events, and whether warnings named the bad ones. Write down what is expected before the run, and leave it beside the outcome.
- **Readable on a phone.** At most 8 inches wide at 150 dpi, and no text under 10 pt: `save_figure` refuses anything wider or smaller. On a phone the site shows a figure at half its pixel width, where 10 pt is about 10 px, in a box that scrolls sideways, with a fading edge and a line under the figure saying so (`theme/figures.html`). Stack or split panels rather than widening a figure.
- **The data beside it.** The data goes to `fig/<name>.csv` (or `fig/<name>.<table>.csv` for a dict of tables, or `fig/<name>.json` where the data are not tables, as in 01, 02 and 17), and both variants are drawn from those files, so `draw` cannot depend on anything else. A presentation fix then redraws from the committed CSV without the raw data: `draw_figure(name, draw)`, or `--redraw` in the template's script. Keep the files small: plot summaries and subsets, not whole raw tables.
- **Alt text.** `fig-alt` says what the figure shows to a reader who cannot see it: the kind of plot, its panels and the pattern that matters, in a sentence or two. The caption says what to read from it.

### Oracles

The point of a study is to compare seis with the original software, not only to find something interesting. So every result a study reports is also computed by the original program it rewrites, the oracle, on the same inputs, and shown beside seis's.

- **The oracles** are the original programs, run as black boxes the way seis's oracle tests run them (`tests/oracle_tests/` and `src/seis/test/reference/` in seis): the binaries that seis's `scripts/build_reference.sh` builds from the sources it vendors, or a build script of the study's own that compiles those sources. Build them from the seis commit the study ran, and never compile or run anything from `data/`. HypoDD is clean room in seis: never read or translate the source of HypoDD or ph2dt. The documented build downloads and compiles it, with its output out of view; otherwise run the binaries only. Never open FilterPicker5.c or evalresp's C source, nor the Fortran of BayesISOLA, Gisola or scisola. Where no original exists (a method known only from a paper), say so.
- **The same inputs.** Give the oracle exactly what seis received: the same files, settings and models. Never tune an input to make the two agree. The seis side stays as the study ran it: each oracle script first checks that its copy of the seis step reproduces the results the study's scripts wrote, and fails otherwise.
- **Scripts.** Oracle runs are numbered scripts in `scripts/` (from `40_`, after the study's own). `run_all.sh` runs them after the study's own scripts, against the results that run wrote, so they work on a study's first run and on a rerun on a newer seis (`CHECK_COMMITTED=1` then checks the committed results, see [Running a study](#running-a-study)). A build script needs only a Fortran or C compiler, `perl` for portable in-place edits, and the seis checkout; follow the flags of seis's reference build (CMake Release) so that the build is the only difference you test. They write `results/oracle_*.csv` or `.json`, and their figures with `scripts/figures.py`, in both themes. Add each oracle to `environment.json` with `--program NAME=VERSION` and to `REPRODUCE.md` (how to build it).
- **Numbers, not impressions.** For each result, show the same table or figure from the oracle, the number of items that are identical, and the largest absolute and relative differences (say where a relative difference means nothing, such as an angle or a residual near zero). Write the tolerances, the observed values and the verdicts into the results too (for example `results/oracle_tolerances.json`), not only into the text. "Identical" means the same to the oracle's printed precision; a tolerance beyond that needs its reason (single against double precision, the tolerances of seis's differential tests in the program's `PORTING.md`).
- **Every difference explained, with evidence.** A difference beyond the tolerance is explained by a documented deviation (cite the program's `PORTING.md`), a compatibility difference, a different random number generator (then show that the distributions agree), or an experiment that isolates the cause, such as seis's legacy mode or a rebuilt original. A defect in seis is called one, with whether seis's `main` still has it. A guess is not an explanation.
- **A difference whose cause is not found goes into an issue** of [seis](https://github.com/seisbrain/seis/issues) or of this repository, one per cause, with what is known and what was tried. The callout then holds only the verdict, the size of the difference in a sentence or two, and the issue's link: no experiments, step tables or partial causes. When a later run settles a difference or a defect, remove its text, and the scripts and results that served only it, without an account of what used to be wrong.

Each section of the report that states a result ends with a collapsed callout:

```markdown
::: {.callout-note .oracle collapse="true"}
## Oracle: <program> <version> — <verdict>

<What was compared>: <how many items are identical>, and <the worst difference> against <its tolerance>. They are not identical because <the reason, with its evidence>.

How the oracle was run and on which inputs; the same table or figure; the differences and their explanations.
:::
```

The title reads at a glance: at most 70 characters after `## `, an em dash before the verdict, and the verdict exactly one of these:

| Verdict | When |
|---|---|
| `identical` | the same to the oracle's printed precision |
| `agrees within tolerance` | the differences are within a stated tolerance with its reason |
| `agrees within random variation` | the programs draw different random numbers, and the distributions agree (seis's Monte-Carlo test limits, or the oracle's own spread) |
| `differs: documented deviation` | beyond tolerance, from a deviation in the program's `PORTING.md`, shown by an experiment |
| `differs: seis defect` | beyond tolerance, from a defect in seis (say whether `main` still has it) |
| `differs: not explained` | beyond tolerance, and the cause was not found: the callout links the issue that tracks it |

A result no original program can check gets `## Oracle: none — <reason in a few words>`. The first sentence of the body carries the numbers: what was compared, how many items are identical, and the worst difference against its tolerance. Under any verdict but `identical`, the body also says why the results are not identical, in a few sentences (`differs: not explained`: the issue's link instead).

`tools/check_oracles.sh` (CI) fails on a study without an oracle callout, unless `tools/oracles-pending.txt` lists it; on a section (a `##` heading outside any div, to the next one) without one, unless its heading, without its number and attributes, is one of the sections that state no result (`UNCHECKED` in the script: The question, Data, Methods, Changes since the previous run, Bugs and friction found in seis, References, Reproduce, Environment); and on an oracle callout that is not a collapsed note (`.callout-note`, `collapse="true"`), whose title is not in this form with one of these verdicts or is longer than 70 characters, that has no text under its title, or that is not closed. It also fails on a `differs: not explained` callout without a link to an issue of seisbrain/seis or seisbrain/seis_studies, unless `tools/issues-pending.txt` lists the study. Examples in code blocks and HTML comments do not count.

## The site

The site is a Quarto website (`_quarto.yml`). Locally:

```bash
quarto preview                        # serves the site; studies are not executed
tools/build_reproduce.sh _site        # after `quarto render`: builds each reproduce.zip
python -m unittest discover -s tools  # tests of tools/environment.py
bash tools/test_check_figures.sh      # and of the CI checks
bash tools/test_check_frozen.sh
bash tools/test_check_page_top.sh
bash tools/test_check_oracles.sh
tools/check_page_top.sh _site         # after `quarto render`: the AI warning, findings and numbers
CHROME=... tools/check_theme_hook.sh  # after `quarto render`: the seis docs can set a study's theme
```

`.github/workflows/pages.yaml` renders the site on every pull request and publishes it to GitHub Pages from `main`. It installs no Python: `tools/check_frozen.sh` fails first if a page with code cells has no frozen results, `tools/check_figures.sh` if a figure has no dark variant, `tools/check_oracles.sh` if a study has no oracle callout, and the render fails if Quarto tries to execute anything. A filter (`tools/quarto/figures.lua`) links each figure to its file and swaps in its dark variant. A post-render script (`tools/quarto/studies-json.lua`) writes `studies.json`, which the seis documentation reads to make its "Case Studies" pages. A filter (`tools/quarto/page-top.lua`) numbers each study's title and opens every page with the AI warning, then the study's finding; `tools/check_page_top.sh` checks them after the render. When embedded there, a study page hides its navbar and title (`theme/embed.html`, `theme/common.scss`), and its AI warning once the seis page has called `seisStudyTheme`, if the seis page shows the same warning above it (a warning callout saying "not reviewed by a human"); the seis page sets its height and its theme, through `seisStudyTheme` in `theme/embed.html`, which does not store the theme, so the studies site keeps opening in its reader's own. `seisStudyTheme` calls a function internal to Quarto's page script, so after the render CI checks it in headless Chrome (`tools/check_theme_hook.sh`); after a Quarto upgrade that fails it, update `theme/embed.html`.
