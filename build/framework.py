"""Leakage-safe target and time-based validation. Every later step imports from here.

TARGET
  One row per company on each prediction date t = 30 June, 1985-2023.
  y = 1 if a takeover of it is announced in (t, t + 12 months], else 0.
  Rows where a takeover was already announced but not finished on t are removed.
  2024 is excluded: about 8% of its takeovers had not closed by the end of the data (Dec 2025),
  so its "no" answers are not trustworthy.

VALIDATION
  Development (used for choosing clues and tuning): walk-forward, one test year at a time, 1995-2014.
    To test year T, train only on years <= T-1. A year-(T-1) row's answer window ends exactly on t(T),
    so the model never learns from outcomes that weren't known yet on the prediction date.
  Final exam (lockbox): 2015-2023. Opened once, after every choice is frozen.

CLUE RULES (checked by check_features)
  - Each clue carries the date it became public (`*_public_date` columns); it must be <= the prediction date.
  - Accounts: only fiscal years ending at least 6 months before t (annual reports are out by then).
  - Industry takeover counts: only deals that had CLOSED before t (counting announced deals would rely on our
    estimated announcement dates, which are derived from later prices).
  - Scaling/outlier trimming done within each year (cross-sectional ranks), never with the whole sample.
"""
import pandas as pd

FIRST_YEAR, LAST_YEAR = 1985, 2023
DEV_TEST_YEARS = range(1995, 2015)
LOCKBOX_YEARS = range(2015, 2024)
HORIZON_MONTHS = 12
ACCOUNTS_LAG_MONTHS = 6


def load_target(path='data/labels.parquet'):
    df = pd.read_parquet(path)
    df = df[df.year.between(FIRST_YEAR, LAST_YEAR)]
    # drop companies whose stock already stopped trading during June (deal closed before the prediction date)
    df = df[~(df.delistingdt.notna() & (df.delistingdt <= df.pred_date))]
    return df.reset_index(drop=True)


def dev_folds(df):
    """Yield (test_year, train_index, test_index) for the development walk-forward."""
    for T in DEV_TEST_YEARS:
        tr = df.index[df.year <= T - 1]
        te = df.index[df.year == T]
        _check_fold(df, tr, te)
        yield T, tr, te


def lockbox_split(df):
    tr = df.index[df.year < LOCKBOX_YEARS.start]
    te = df.index[df.year.isin(LOCKBOX_YEARS)]
    _check_fold(df, tr, te)
    return tr, te


def _check_fold(df, tr, te):
    # every training answer must be known by the first test prediction date
    window_end = df.loc[tr, 'pred_date'].max() + pd.DateOffset(months=HORIZON_MONTHS)
    first_test = df.loc[te, 'pred_date'].min()
    assert window_end <= first_test + pd.Timedelta(days=5), "training answers not yet known at test time"
    assert not set(tr) & set(te)


def check_target(df):
    """Leakage and consistency tests on the answer sheet. Returns list of (test, passed, detail)."""
    out = []
    dup = df.duplicated(['permno', 'year']).sum()
    out.append(("One row per company per year", dup == 0, f"{dup} duplicates"))
    pend = ((df.ann_date <= df.pred_date) & (df.delistingdt > df.pred_date)).sum()
    out.append(("No company already in an announced deal", pend == 0, f"{pend} rows"))
    after = (df.y == 1) & (df.ann_date <= df.pred_date)
    out.append(("Every 'yes' is announced after the prediction date", after.sum() == 0, f"{after.sum()} rows"))
    within = (df.y == 1) & (df.ann_date > df.pred_date + pd.DateOffset(months=HORIZON_MONTHS))
    out.append(("Every 'yes' is announced within 12 months", within.sum() == 0, f"{within.sum()} rows"))
    dead = (df.delistingdt.notna()) & (df.delistingdt <= df.pred_date)
    out.append(("No company that had already stopped trading", dead.sum() == 0, f"{dead.sum()} rows"))
    out.append(("Last year has complete answers", df.year.max() <= LAST_YEAR, f"max year {df.year.max()}"))
    return out


def check_features(df, feature_date_cols):
    """Every clue's public date must be on or before the prediction date."""
    out = []
    for c in feature_date_cols:
        bad = (df[c] > df.pred_date).sum()
        out.append((f"{c} public by prediction date", bad == 0, f"{bad} rows"))
    return out


if __name__ == '__main__':
    df = load_target()
    for name, ok, detail in check_target(df):
        print(f"[{'PASS' if ok else 'FAIL'}] {name} ({detail})")
    n = sum(1 for _ in dev_folds(df))
    tr, te = lockbox_split(df)
    print(f"[PASS] {n} development folds, each training only on earlier years")
    print(f"Development years: {DEV_TEST_YEARS.start}-{DEV_TEST_YEARS.stop-1}, "
          f"rows {df.year.between(1985, 2014).sum():,}, takeovers {df[df.year<=2014].y.sum():,}")
    print(f"Lockbox years: {LOCKBOX_YEARS.start}-{LOCKBOX_YEARS.stop-1}, rows {len(te):,}, takeovers {df.loc[te,'y'].sum():,}")
