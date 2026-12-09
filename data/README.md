# Data (not included)

The dataset is derived from WRDS (CRSP, Compustat, I/B/E/S, BoardEx, Fama-French) under an IE University academic
licence and cannot be redistributed publicly. Put these three files here before running the notebook:

| File | Content |
|---|---|
| `panel.parquet` (or `.csv.gz` / `.csv`) | one row per company per year, 1985-2023: target, predictors, publication dates |
| `returns.parquet` (or `.csv.gz` / `.csv`) | monthly stock returns, Jul 1995 - Jun 2024 |
| `factors.parquet` (or `.csv.gz` / `.csv`) | Fama-French factors, momentum, T-bill rate, CRSP value-weighted market return |

**Professor / grader:** the three files have been shared with you privately.
**Anyone else with WRDS access:** the scripts in `build/` show how they were pulled and built (see the main README).
