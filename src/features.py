
import pandas as pd
import numpy as np


def engineer_features(df):

    df = df.copy()

    dates = pd.to_datetime(
        df["application_date"],
        errors="coerce"
    )

    # Date decomposition
    df["application_year"] = dates.dt.year
    df["application_month"] = dates.dt.month
    df["application_weekday"] = dates.dt.dayofweek

    # Interaction features
    df["income_loan_ratio"] = (
        df["income"] /
        df["loan_amount"].replace(0, np.nan)
    )

    df["debt_income_ratio"] = (
        df["existing_debt"] /
        (df["income"] * 12).replace(0, np.nan)
    )

    # Log transformation
    df["log_loan_amount"] = np.log1p(
        df["loan_amount"].clip(lower=0)
    )

    df["log_income"] = np.log1p(
        df["income"].clip(lower=0)
    )

    df = df.replace([np.inf, -np.inf], np.nan)

    return df.drop(
        columns=[
            "customer_id",
            "application_date",
            "default"
        ],
        errors="ignore"
    )
