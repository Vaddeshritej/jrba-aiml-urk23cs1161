"""Task 1 - load, clean and explore the MFN customer data."""
import os
import sys

import matplotlib
matplotlib.use("Agg")  # draw charts straight to a file, no window needed
import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_PATH = "data/customers.csv"


def load_raw(path):
    """Read every value as text, exactly as stored in the file."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (Claude), checked by me
def clean_customers(raw):
    """Apply rules R1-R8 in order and return a NEW DataFrame."""
    df = raw.copy()  # the input must not change

    # R1: strip spaces at the start and end of every value
    df = df.apply(lambda col: col.str.strip())

    # R2: Title case for plan and area_type
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: monthly_fee -> whole number ("Rs 1,099" -> 1099)
    # AI-assisted (Claude), checked by me
    fee = df["monthly_fee"].str.replace(r"(?i)rs\.?|,", "", regex=True).str.strip()
    df["monthly_fee"] = fee.astype(int)

    # R4: churned Yes/No (any case) -> 1/0; drop anything else
    # AI-assisted (Claude), checked by me
    outcome = df["churned"].str.lower().map({"yes": 1, "no": 0})
    df = df[outcome.notna()].copy()
    df["churned"] = outcome[outcome.notna()].astype(int)

    # R5: drop repeated customer_id rows, keep the first
    df = df.drop_duplicates(subset="customer_id", keep="first")

    # R6: tenure_months must be a whole number of at least 1
    # AI-assisted (Claude), checked by me
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    ok = tenure.notna() & (tenure >= 1) & (tenure == tenure.round())
    df = df[ok].copy()
    df["tenure_months"] = tenure[ok].astype(int)

    # R7: avg_speed_mbps -> number; missing values stay NaN (filled later in the pipeline)
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: count columns -> int, keep the 13 original columns, reset the index
    for col in ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]:
        df[col] = df[col].astype(int)

    return df[list(raw.columns)].reset_index(drop=True)


def churn_rate_by(df, column):
    """Churn rate in % for each value of `column`, 1 decimal, sorted by value."""
    return (df.groupby(column)["churned"].mean() * 100).round(1).sort_index()


# AI-assisted (Claude), checked by me
def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else DEFAULT_PATH

    raw = load_raw(path)
    clean = clean_customers(raw)

    os.makedirs("out", exist_ok=True)
    clean.to_csv("out/customers_clean.csv", index=False)

    # AI-assisted (Claude), checked by me
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col in zip(axes, ["payment_mode", "support_calls_last_3m"]):
        rates = churn_rate_by(clean, col)
        ax.bar(rates.index.astype(str), rates.values, color="#2a6f97")
        ax.set_title(f"Churn % by {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Churn rate (%)")
    fig.tight_layout()
    fig.savefig("out/eda.png", dpi=150)
    plt.close(fig)

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {int(clean['avg_speed_mbps'].isna().sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())