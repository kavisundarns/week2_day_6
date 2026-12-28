
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder
)


def build_preprocessor(engineered_data):

    numeric_cols = engineered_data.select_dtypes(
        include=np.number
    ).columns.tolist()

    nominal_cols = [
        "employment_type",
        "loan_purpose"
    ]

    ordinal_cols = ["education"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    nominal_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OrdinalEncoder(
            categories=[
                ["School", "Graduate", "Postgraduate"]
            ],
            handle_unknown="use_encoded_value",
            unknown_value=-1
        ))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("nominal", nominal_pipeline, nominal_cols),
        ("ordinal", ordinal_pipeline, ordinal_cols)
    ], remainder="drop")
