"""Development-only case bootstrap for the Part 2 Q3a OLS coefficients."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "part2"

DEV_PATH = ROOT / "data" / "clean_data" / "eda_training.csv"
RAW_PATH = ROOT / "data" / "calenviroscreen.csv"

PREDICTORS = [
    "poverty",
    "unemployment",
    "linguistic_isolation",
    "ozone",
    "pm2_5",
]
VARIABLES = ["asthma", *PREDICTORS]
REGION_LEVELS = ["Bay Area", "Other", "San Joaquin Valley", "SoCal"]
FORMULA = (
    "asthma ~ poverty + unemployment + linguistic_isolation + "
    "ozone + pm2_5 + C(region)"
)

# Raised from 2000 after seed_stability_check showed CI endpoints shifting
# enough across seeds (notably region contrasts) to affect reporting precision.
N_BOOT = 5000
ALPHA = 0.05
RANDOM_STATE = 42
STABILITY_SEEDS = (42, 7, 123, 2024)
STABILITY_B = 2000


def tract_id(series: pd.Series) -> pd.Series:
    """Match part2_inference.R: strip whitespace and trailing .0 from tract IDs."""
    return series.astype(str).str.strip().str.replace(r"\.0+$", "", regex=True)


def load_development_imputed() -> pd.DataFrame:
    """Same Q3a frame as part2_inference.R: drop missing asthma, median-impute predictors."""
    na_values = ["", "NA", "N/A"]
    dev = pd.read_csv(DEV_PATH, dtype={"census_tract": str}, na_values=na_values)
    raw = pd.read_csv(RAW_PATH, dtype={"census_tract": str}, na_values=na_values)

    dev_ids = tract_id(dev["census_tract"])
    raw_ids = tract_id(raw["census_tract"])

    if (
        len(dev) != 6428
        or len(raw) != 8035
        or dev_ids.isna().any()
        or raw_ids.isna().any()
        or dev_ids.duplicated().any()
        or raw_ids.duplicated().any()
    ):
        raise ValueError("Inputs do not match the expected Part 1 split.")

    raw_pos = pd.Series(np.arange(len(raw_ids)), index=raw_ids)
    try:
        matched = raw_pos.loc[dev_ids].to_numpy()
    except KeyError as exc:
        raise ValueError("Development tracts missing from raw data.") from exc

    # Rebuild from raw so Part 1 imputation is not inherited.
    development = raw.iloc[matched][VARIABLES].copy()
    development["region"] = pd.Categorical(
        dev["region"].to_numpy(), categories=REGION_LEVELS
    )
    if development["region"].isna().any():
        raise ValueError("Development region is missing for some tracts.")

    # Do not impute outcomes.
    development = development.loc[development["asthma"].notna()].copy()

    # Fit medians once on development predictors; apply to this same frame.
    medians = development[PREDICTORS].median(axis=0, skipna=True)
    if not np.isfinite(medians.to_numpy(dtype=float)).all():
        raise ValueError("Development predictor medians are not finite.")
    development[PREDICTORS] = development[PREDICTORS].fillna(medians)

    cols = VARIABLES + ["region"]
    if development[cols].isna().any().any():
        raise ValueError("Imputed development frame still has missing values.")
    return development[cols].reset_index(drop=True)


def fit_ols(data: pd.DataFrame):
    return smf.ols(FORMULA, data=data).fit()


def bootstrap_p_value(samples: np.ndarray) -> float:
    """Two-sided bootstrap p-value for H0: coefficient = 0."""
    n = len(samples)
    if n == 0:
        return np.nan
    p_le = np.mean(samples <= 0.0)
    p_ge = np.mean(samples >= 0.0)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def run_bootstrap(
    base: pd.DataFrame,
    n_boot: int,
    random_state: int,
    alpha: float = ALPHA,
) -> pd.DataFrame:
    """Case-resample OLS coefficients and return percentile CI summaries."""
    n = len(base)
    if n == 0:
        raise ValueError("No development rows available for the OLS specification.")

    point = fit_ols(base)
    terms = list(point.params.index)

    rng = np.random.default_rng(random_state)
    boot = np.full((n_boot, len(terms)), np.nan, dtype=float)
    n_failed = 0

    for b in range(n_boot):
        draw = base.iloc[rng.integers(0, n, size=n)].reset_index(drop=True)
        try:
            fit = fit_ols(draw)
            boot[b, :] = fit.params.reindex(terms).to_numpy(dtype=float)
        except Exception:
            n_failed += 1

    valid = boot[~np.isnan(boot).any(axis=1)]
    if len(valid) < max(100, n_boot // 2):
        raise RuntimeError(
            f"Too many failed bootstrap fits ({n_failed} of {n_boot})."
        )

    lo = alpha / 2.0
    hi = 1.0 - alpha / 2.0
    rows = []
    for j, term in enumerate(terms):
        samples = valid[:, j]
        ci_lower, ci_upper = np.quantile(samples, [lo, hi])
        p_value = bootstrap_p_value(samples)
        rows.append(
            {
                "term": term,
                "estimate": float(point.params[term]),
                "bootstrap_mean": float(np.mean(samples)),
                "ci_lower": float(ci_lower),
                "ci_upper": float(ci_upper),
                "p_value": p_value,
                "significant_at_5_pct": p_value < alpha,
                "n_bootstrap": int(len(valid)),
                "development_n": int(n),
                "seed": int(random_state),
            }
        )

    return pd.DataFrame(rows)


def seed_stability_check(
    base: pd.DataFrame,
    seeds: tuple[int, ...] = STABILITY_SEEDS,
    n_boot: int = STABILITY_B,
    alpha: float = ALPHA,
) -> tuple[pd.DataFrame, bool]:
    """
    Rerun the bootstrap under several seeds and check whether CI endpoints
    (and zero-exclusion) are stable enough for reporting.

    A term is flagged unstable if significance / zero-exclusion flips across
    seeds, or if either CI endpoint moves by more than 5% of the mean CI width.
    Returns (summary_by_term, should_increase_b).
    """
    frames = [
        run_bootstrap(base, n_boot=n_boot, random_state=seed, alpha=alpha)
        for seed in seeds
    ]
    stacked = pd.concat(frames, ignore_index=True)

    rows = []
    should_increase = False
    for term, g in stacked.groupby("term", sort=False):
        lo_min, lo_max = g["ci_lower"].min(), g["ci_lower"].max()
        hi_min, hi_max = g["ci_upper"].min(), g["ci_upper"].max()
        lo_span = float(lo_max - lo_min)
        hi_span = float(hi_max - hi_min)
        width_mean = float((g["ci_upper"] - g["ci_lower"]).mean())
        rel_lo = lo_span / max(width_mean, 1e-12)
        rel_hi = hi_span / max(width_mean, 1e-12)
        sig_set = set(g["significant_at_5_pct"].tolist())
        zero_excl = set(((g["ci_lower"] > 0) | (g["ci_upper"] < 0)).tolist())
        sig_flip = len(sig_set) > 1 or len(zero_excl) > 1
        unstable = sig_flip or rel_lo > 0.05 or rel_hi > 0.05
        if unstable:
            should_increase = True
        rows.append(
            {
                "term": term,
                "ci_lower_min": lo_min,
                "ci_lower_max": lo_max,
                "ci_upper_min": hi_min,
                "ci_upper_max": hi_max,
                "lo_span": lo_span,
                "hi_span": hi_span,
                "rel_lo": rel_lo,
                "rel_hi": rel_hi,
                "sig_flip": sig_flip,
                "unstable": unstable,
            }
        )

    return pd.DataFrame(rows), should_increase


def main() -> None:
    # Medians are fixed once on development, then cases are resampled.
    base = load_development_imputed()
    results = run_bootstrap(base, n_boot=N_BOOT, random_state=RANDOM_STATE)
    out = results.drop(columns=["seed"])

    OUTPUT.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT / "bootstrap_estimates.csv"
    out.to_csv(out_path, index=False)

    print(
        f"Development imputed rows: {int(out['development_n'].iloc[0])}; "
        f"successful replicates: {int(out['n_bootstrap'].iloc[0])} of {N_BOOT}"
    )
    print(out.to_string(index=False))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
