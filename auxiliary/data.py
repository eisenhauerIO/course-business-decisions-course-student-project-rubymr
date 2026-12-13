"""Load and prepare the Card (1995) NLS Young Men data."""

import pandas as pd

REGIONS = [f"reg66{i}" for i in range(2, 10)]  # reg661 (New England) is omitted
CONTROLS = ["black", "smsa", "south", "smsa66", *REGIONS]
FAMILY = [
    "fatheduc_f",
    "motheduc_f",
    "fatheduc_miss",
    "motheduc_miss",
    "momdad14",
    "sinmom14",
]

LABELS = {
    "lwage": "Log hourly wage (1976)",
    "wage": "Hourly wage, cents (1976)",
    "educ": "Years of schooling",
    "exper": "Potential experience",
    "expersq": "Potential experience squared",
    "age": "Age in 1976",
    "nearc4": "Grew up near a 4-year college",
    "nearc2": "Grew up near a 2-year college",
    "black": "Black",
    "smsa": "Lives in SMSA (1976)",
    "south": "Lives in the South (1976)",
    "smsa66": "Lived in SMSA (1966)",
    "fatheduc": "Father's years of schooling",
    "motheduc": "Mother's years of schooling",
    "momdad14": "Lived with both parents at 14",
    "IQ": "IQ score",
    "KWW": "Knowledge of the World of Work score",
}


def load_card(path="data/card.csv"):
    """Read the Card data and construct the variables used in the notebook.

    Args:
        path (str): Location of the csv file.

    Returns:
        pd.DataFrame: Data with a constant, squared terms, imputed family
        background variables (plus missing-value indicators) and groupings
        by parental education.
    """
    df = pd.read_csv(path).drop(columns=["rownames"])
    df["const"] = 1.0
    df["agesq"] = df["age"] ** 2
    df["wage_dollars"] = df["wage"] / 100

    # Card keeps observations with missing parental education by imputing the
    # mean and adding a missing-value indicator.
    for var in ["fatheduc", "motheduc"]:
        df[f"{var}_miss"] = df[var].isna().astype(float)
        df[f"{var}_f"] = df[var].fillna(df[var].mean())

    df["pared"] = df[["fatheduc", "motheduc"]].mean(axis=1)
    df["pared_quartile"] = pd.qcut(
        df["pared"], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]
    )
    df["low_momed"] = (df["motheduc"] < 12).astype(float).where(df["motheduc"].notna())
    df["low_dadeduc"] = (
        (df["fatheduc"] < 12).astype(float).where(df["fatheduc"].notna())
    )
    df["college"] = (df["educ"] >= 16).astype(float)
    return df
