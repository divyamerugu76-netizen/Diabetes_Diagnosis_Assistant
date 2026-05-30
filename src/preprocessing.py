"""
src/preprocessing.py
Cleans, encodes, and returns a fully numeric DataFrame ready for the pipeline.
Accepts a DataFrame directly — no file path required.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder

NUMERIC_FEATURES = [
    'time_in_hospital', 'num_lab_procedures', 'num_procedures',
    'num_medications', 'number_outpatient', 'number_emergency',
    'number_inpatient', 'number_diagnoses'
]

CATEGORICAL_FEATURES = [
    'age', 'gender', 'admission_type_id', 'discharge_disposition_id',
    'admission_source_id', 'max_glu_serum', 'A1Cresult', 'change',
    'diabetesMed'
]

IMPORTANT_DRUGS = ['metformin', 'insulin', 'glipizide']


def preprocess_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess a raw diabetic DataFrame.

    Parameters
    ----------
    data : pd.DataFrame
        Raw DataFrame loaded from the CSV upload.

    Returns
    -------
    pd.DataFrame
        Cleaned, encoded, fully numeric DataFrame.
    """
    data = data.copy()
    data.replace('?', pd.NA, inplace=True)

    all_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + IMPORTANT_DRUGS

    # Keep only known columns that exist in the upload
    available = [c for c in all_cols if c in data.columns]
    missing   = [c for c in all_cols if c not in data.columns]
    if missing:
        print(f"  Warning: missing columns ignored: {missing}")

    df = data[available].copy()

    # Encode categoricals
    le = LabelEncoder()
    for col in [c for c in CATEGORICAL_FEATURES + IMPORTANT_DRUGS if c in df.columns]:
        df[col] = df[col].fillna('Unknown')
        df[col] = le.fit_transform(df[col].astype(str))

    # Fill numeric NaNs with median
    num_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    print(f"  Preprocessed {len(df)} rows, {len(df.columns)} features.")
    return df


# Keep backward-compatible loader for CLI use
def load_and_preprocess(filepath: str) -> pd.DataFrame:
    """Load a CSV file and preprocess it."""
    data = pd.read_csv(filepath)
    return preprocess_dataframe(data)