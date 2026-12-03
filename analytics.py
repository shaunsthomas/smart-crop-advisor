"""
Analytics & Power BI Export Module.
Summarizes the Kaggle crop and yield datasets for charts and Power BI.
"""

import pandas as pd


def load_clean_crop_data():
    """Load the crop recommendation dataset."""
    return pd.read_csv("data/Crop_recommendation.csv").dropna().drop_duplicates()


def load_clean_yield_data():
    """Load and clean the Indian crop yield dataset."""
    df = pd.read_csv("data/crop_yield.csv")
    df.columns = df.columns.str.strip()
    for col in ["Crop", "Season", "State"]:
        df[col] = df[col].astype(str).str.strip().str.title()
    return df.dropna(subset=["Crop", "Season", "State", "Area", "Annual_Rainfall", "Yield"])


def get_overview_metrics(crop_df, yield_df):
    """Return high-level dataset statistics for KPI cards."""
    return {
        "crop_records": len(crop_df),
        "unique_crops": int(crop_df["label"].nunique()),
        "yield_records": len(yield_df),
        "states_covered": int(yield_df["State"].nunique()),
    }


def get_state_yield_summary(yield_df):
    """Aggregate average yield and rainfall by State and Crop for Power BI."""
    return (
        yield_df.groupby(["State", "Crop"], as_index=False)[["Yield", "Annual_Rainfall", "Area"]]
        .mean()
        .round(2)
    )