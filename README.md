# Predicting Takeover Targets with Gradient-Boosted Trees

Nicolas Millones · AI for Finance, MiF AG-2 · IE University · Final Capstone Project, Type A (free application)

Every year on 30 June, the model ranks each US-listed common stock by the probability that a takeover of the company
will be announced in the next 12 months. It uses only information that was public on that date. The ranking is tested
on 2015–2023, a period locked until all modelling choices were frozen. It is then tested in a trading backtest whose
rules were fixed before any return was computed, with transaction costs, a size-matched benchmark and Carhart alpha.

Manuscript: [`Millones_Nicolas_Capstone_Manuscript.pdf`](Millones_Nicolas_Capstone_Manuscript.pdf)

## How to reproduce the manuscript (about 5 minutes on a laptop)

1. **Get the data.** The dataset is derived from WRDS under an IE University academic licence, so it is not in this
   public repository (see [`data/README.md`](data/README.md)). The professor has received the three files privately.
   Put `panel`, `returns` and `factors` in `data/`, in any of three formats: `.parquet`, `.csv.gz` or `.csv`.
2. **Install the dependencies** (tested with Python 3.12):
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Run the notebook** from start to finish:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace MA_target_prediction.ipynb
   ```
   You can also open it in Jupyter and choose *Restart kernel and run all*.

The notebook reads only the files in `data/` and makes no database calls. It rebuilds every table and figure in the
manuscript and writes:
- `figures/fig1`–`fig7`;
- `results/results.json`, which holds every number quoted in the text;
- `results/backtest_monthly.parquet`.

The model is deterministic (`random_state=0`), so a fresh run gives the manuscript's numbers exactly.

## What the notebook does

| Section | Content |
|---|---|
| 1 | Data, target definition, takeover base rate by year |
| 2 | Anti-leakage rules, checked with assertions (publication dates ≤ 30 June; walk-forward folds) |
| 3 | Predictors from the takeover literature, within-year percentile ranks, missing values |
| 4 | Success metrics (top-100 hits, top-10% rate, AUC) |
| 5 | Benchmarks and model choice on development years (tuning 1995–2004, checking 2005–14) |
| 6 | Final exam on 2015–2023 (opened once), placebo test with shuffled answers |
| 7 | What the model learned: calibration and predictor importance |
| 8 | Error analysis and a second filtering layer |
| 9 | Trading backtest: costs, size-matched benchmark, Sharpe, drawdown, turnover, Carhart alpha (Newey–West) |
| 10 | Robustness: noise in the inputs, up and down market years |
| 11 | Summary |

## Repository map

| Path | What it is |
|---|---|
| `MA_target_prediction.ipynb` | The reproducible analysis, saved with its outputs |
| `Millones_Nicolas_Capstone_Manuscript.pdf` | The manuscript |
| `requirements.txt` | Exact package versions |
| `data/` | Empty in the public repository; see `data/README.md` |
| `figures/`, `results/` | Outputs written by the notebook |
| `build/` | Scripts that pulled the raw WRDS tables and built the dataset (record of provenance; need a WRDS account) |

## How the dataset was built (`build/`, needs WRDS)

The scripts show how the files in `data/` were produced. They are not needed to reproduce the manuscript. They read
the WRDS username from `~/.pgpass` and write intermediate files to `data/`.

| Script | Step |
|---|---|
| `framework.py` | Anti-leakage rules: target window, walk-forward folds, assertions |
| `10_build_labels.py` | Universe (CRSP v2 common stocks), target (CRSP merger delistings, estimated announcement month), CRSP–Compustat link |
| `20_build_clues.py` | Point-in-time Compustat quarterly predictors (report-date gated, trailing-12-month flows, within-year trimming) |
| `25_pull_groupB.py`, `26_groupB.py` | R&D intensity; CEO age and tenure (tested, rejected) |
| `50_final_exam.py` | The one-time exam on 2015–2023 with the frozen model (settings frozen 27 Nov 2026) |
| `61`–`65` | Second-layer signals: failure screen, rival takeovers, I/B/E/S guidance, BoardEx interim CEO |
| `64_pull_returns.py`, `70`, `71` | Returns and factors; predictions for all years; backtest |
| `80_export_capstone.py` | Writes the three files in `data/` |
| `rd_missing_check.py` | Extra check: is R&D useful beyond "reports R&D or not"? |

## Data sources

All data comes from WRDS (IE University academic licence):
- CRSP monthly stock file (v2), delistings and market indices;
- Compustat North America quarterly;
- I/B/E/S company guidance;
- BoardEx role histories;
- ExecuComp;
- Fama–French factors and momentum.
