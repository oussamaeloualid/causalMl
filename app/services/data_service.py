import pandas as pd
from collections import namedtuple
import csv
from datetime import datetime
from typing import List
'''
def load_data(filepath):
    df = pd.read_csv(filepath)

    # 🔥 caso: filas con \t dentro (pero columnas OK)
    if df.shape[1] == 1 or "\t" in str(df.iloc[0].values):
        raw = df.iloc[:, 0].astype(str)

        split_data = raw.str.split("\t", expand=True)

        # usar header original si existe
        if len(split_data.columns) > 1:
            split_data.columns = split_data.iloc[0]
            df = split_data[1:].reset_index(drop=True)

    return df'''

def validate_columns(df: pd.DataFrame, treatment: str, outcome: str, features: list):
    """
    Validate that selected columns exist in dataset.
    """
    missing_cols = []

    for col in [treatment, outcome] + features:
        if col not in df.columns:
            missing_cols.append(col)

    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")


def validate_binary_column(df: pd.DataFrame, column: str):
    """
    Ensure column is binary (0/1).
    """
    unique_values = df[column].dropna().unique()

    if not set(unique_values).issubset({0, 1}):
        raise ValueError(f"Column '{column}' must be binary (0/1).")

def load_dataset(path: str) -> pd.DataFrame:
    """Load a CSV/TSV dataset from given path with auto-detection of delimiter.

    This service isolates file I/O so other modules remain testable.
    Auto-detects common delimiters: comma, tab, semicolon.
    """
    # Try different delimiters
    for sep in ['\t', ',', ';']:
        try:
            df = pd.read_csv(path, sep=sep).replace('\t', ',')
            df = df.dropna()
            # Validate that we got a reasonable number of columns (more than 1)
            if df.shape[1] > 1:
                return df
        except Exception:
            continue
    
    # Fallback to default comma-separated if nothing worked
    return pd.read_csv(path)
# ────────────────────────────────────────────────
# Example usage:

# customers = load_customer_data_namedtuple("marketing_campaign.tsv")
#
# # Access like this:
# for cust in customers[:3]:
#     print(f"{cust.ID} | {cust.Education} | Income: {cust.Income} | Birth: {cust.Year_Birth}")
#     print(f"  Wines: {cust.MntWines}  |  Dt: {cust.Dt_Customer}")
def split_data(df: pd.DataFrame, treatment: str, outcome: str, features: list):
    """
    Split dataset into X, T, Y.
    """
    X = df[features]
    T = df[treatment]
    Y = df[outcome]

    return X, T, Y


def prepare_data(filepath: str, treatment: str, outcome: str, features: list):
    """
    Full pipeline:
    - Load data
    - Validate
    - Clean
    - Split
    """
    df = load_dataset(filepath)

    validate_columns(df, treatment, outcome, features)
    validate_binary_column(df, treatment)
    validate_binary_column(df, outcome)

    df = load_dataset(filepath)

    X, T, Y = split_data(df, treatment, outcome, features)

    return {
        "df": df,
        "X": X,
        "T": T,
        "Y": Y
    }