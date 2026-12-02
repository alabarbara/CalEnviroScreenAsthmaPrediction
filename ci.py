"""Horizontal forest plot of bootstrap 95% CIs for Part 2 Q3a OLS coefficients."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
BOOTSTRAP_PATH = ROOT / "data" / "part2" / "bootstrap_estimates.csv"
OUT_DIR = ROOT / "docs"
OUT_PATH = OUT_DIR / "bootstrap_confidence_intervals.png"

# Display order (top → bottom) and readable labels.
TERM_LABELS = [
    ("Intercept", "Intercept"),
    ("poverty", "Poverty"),
    ("unemployment", "Unemployment"),
    ("linguistic_isolation", "Linguistic isolation"),
    ("ozone", "Ozone"),
    ("pm2_5", "PM2.5"),
    ("C(region)[T.Other]", "Region: Other"),
    ("C(region)[T.San Joaquin Valley]", "Region: San Joaquin Valley"),
    ("C(region)[T.SoCal]", "Region: SoCal"),
]


def main() -> None:
    raw = pd.read_csv(BOOTSTRAP_PATH)
    order = [term for term, _ in TERM_LABELS]
    labels = {term: label for term, label in TERM_LABELS}
    df = raw.set_index("term").loc[order].reset_index()
    df["label"] = df["term"].map(labels)

    # Forest-plot convention: first listed term at the top.
    y = list(range(len(df) - 1, -1, -1))
    x = df["estimate"].to_numpy(dtype=float)
    xerr = [
        x - df["ci_lower"].to_numpy(dtype=float),
        df["ci_upper"].to_numpy(dtype=float) - x,
    ]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.errorbar(
        x,
        y,
        xerr=xerr,
        fmt="D",
        color="#d62728",
        ecolor="#7f7f7f",
        elinewidth=1.4,
        capsize=3.5,
        markersize=7,
        markeredgecolor="#d62728",
        markerfacecolor="#d62728",
        linestyle="none",
        zorder=3,
    )
    ax.axvline(0.0, color="#4d4d4d", linewidth=0.9, linestyle="--", zorder=1)

    ax.set_yticks(y)
    ax.set_yticklabels(df["label"].tolist())
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")
    ax.grid(True, axis="x", linestyle=":", linewidth=0.7, alpha=0.7)
    ax.grid(False, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
