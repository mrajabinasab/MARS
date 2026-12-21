# MARS: Magnitude-Aware Rank Statistics

MARS compares methods (e.g. classifiers) across observations (e.g. datasets) like standard average ranks, but also takes
into account by how much a method loses. It produces critical difference (CD) diagrams for standard ranks and for MARS,
a trade-off diagram, and CSV reports.

## Method in brief

- **Score.** Within each dataset, ranks `r_ij` (1 = best, ties averaged) are multiplied by `w_ij = 1 + gamma * P_ij`, where
  `P_ij` is the mid-distribution function of the gap to the best method, `y_i,max - y_ij`, over all strictly positive
  gaps pooled across datasets (`P = 0` for the best method). The score of a method is the mean of `r_ij * w_ij`
  (lower is better). `gamma = 0` gives the standard ranks. Gaps only need to be ordinally comparable across datasets.
- **Resolution.** Values are rounded to multiples of `delta` before ranking, so differences below `delta` are ties.
  `--delta auto` uses the median run-to-run standard deviation when a `run` column is given, and 0 otherwise.
  Use `--delta 0` when the runs are different datasets (e.g. downsampled versions) rather than repeated runs of the
  same experiment, since their spread is then not a measurement resolution.
- **Magnitude coefficient.** `gamma` is selected to maximise `min(rho_U, rho_P)`, the smaller of the permutation-null correlations of the
  score with the ranks and with the gap percentiles (rho^2 is the Pitman asymptotic relative efficiency against rank
  and against magnitude alternatives). The maximiser has a closed form and is capped at 10. It depends only on the
  within-dataset multisets, so it does not change the null distribution.
- **Critical difference.** `CD = q_{alpha,k,inf} * sqrt(k * sum_i s_i^2 / ((k - 1) N^2))`, with `s_i^2` the within-dataset
  variance of the scores. It is derived from the exact permutation-null variance, equals the Nemenyi CD for standard
  ranks, and applies to any score computed within datasets (MARS, ranks, Quade, aligned ranks, raw values).
- **Global test.** Exact permutation test of the variance of the mean scores.
- **Trade-off diagram.** Position of each method as `gamma` grows from 0 (standard ranks on the `delta` grid) to 10 (`*_path.pdf`).

## Input

CSV with columns `observation`, `subject`, `value` (higher is better) and, optionally, `run` for repeated runs.

```csv
observation,subject,value,run
Dataset_01,RandomForest,0.8731,0
Dataset_01,XGBoost,0.9012,0
```

## Usage

```bash
python mars.py --input results.csv --standard --mars
```

| Argument | Description |
|---|---|
| `--input` | input CSV |
| `--standard`, `--mars` | standard and/or MARS analysis (default: MARS) |
| `--gamma` | `auto` (default) or a number >= 0 |
| `--delta` | `auto` (default) or a resolution in metric units |
| `--standard-test` | cliques of the standard diagram: `nemenyi` (default, same CD as MARS with gamma = 0) or `holm` |
| `--alpha` | significance level (default 0.05) |
| `--perms` | permutations of the global test (default 10,000) |
| `--exact-cd` | also report the permutation CD |
| `--color`, `--bw` | colour or black-and-white diagrams |
| `--name`, `--seed` | figure title prefix, random seed |
| `--fig-width` | width of every diagram in inches (default 3.2: one AAAI column, or two side by side on a 6.5 in page) |
| `--font-size`, `--title-size` | font size of all labels and of the title in points (default 9) |
| `--line-width` | line width in points (default 0.8) |
| `--score-label` | prefix of the score line (default `Rank` / `MARS Score`) |
| `--no-title` | omit the diagram title |

### Figure size and fonts

Diagrams are drawn at their final print size, so fonts print at exactly `--font-size` points when the PDF is included
without scaling (`\includegraphics{x_mars.pdf}`). In Python, `mars.set_style(width=3.3, font_size=9)` changes the
defaults, and `mars.FigStyle` holds every size. All text uses Times New Roman; where it is not installed, the
metrically identical Liberation Serif is used (mathematics in STIX).

Outputs: `<input>_std.pdf`, `<input>_mars.pdf`, `<input>_path.pdf`, `<input>_std_report.csv`, `<input>_mars_report.csv`
(scores, gamma, delta, ARE, global tests, CD, pairwise Wilcoxon-Holm tests on the raw values).

## Reproducing the paper

```bash
python run_all.py --dami dami_evaluation             # full study, about 30 to 60 minutes
python run_all.py --quick                             # smoke test
```

`dami_evaluation/` is created by `python fetch_dami.py`: the evaluation tables of Campos et al. (2016, DAMI 30:891-927),
https://www.dbs.ifi.lmu.de/research/outlier-evaluation/DAMI/. Without `--dami`, the real-data case study is skipped.
All outputs go to `results/`; the diagrams are also copied to `results/tex/` under the file names used in the manuscript.

- `simulations.py`: scenarios S1 to S8, the factorial data-generating processes and the null models.
- `run_all.py`: scenario diagrams, replicate study, calibration under H0, selector diagnostics, factorial study,
  real-data case study.
- `make_framework.py`: the framework figure (Figure 1), computed from one draw of Scenario 2.
- `fetch_dami.py`: downloads the evaluation tables of Campos et al. (2016) used in the case study.

Requirements: numpy, scipy, pandas, networkx, matplotlib. The results in the paper were produced with Python 3.13.18,
numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, networkx 3.7 and matplotlib 3.11.2 (pinned in `requirements.txt`):

```bash
pip install -r requirements.txt
```

All random steps use fixed seeds derived from `SEED = 2026` in `run_all.py`, so `python run_all.py --dami dami_evaluation`
reproduces every number, table and figure of the paper; `--quick` uses fewer replicates and gives different numbers.

## License

MIT, see `LICENSE`.

The critical difference diagram visualization is inspired by https://github.com/hfawaz/cd-diagram.
