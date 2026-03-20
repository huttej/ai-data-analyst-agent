import pandas as pd


def inspect_dataset(df: pd.DataFrame) -> dict:
    """Inspect the dataset and return metadata."""
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "total_missing": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
    }


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset by removing duplicates and filling missing values."""
    df = df.copy()

    # Remove duplicates
    df = df.drop_duplicates()

    # Fill numeric columns with median
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    # Fill categorical columns with mode
    categorical_cols = df.select_dtypes(include="object").columns
    for col in categorical_cols:
        if not df[col].mode().empty:
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


def dataset_statistics(df: pd.DataFrame) -> str:
    """Generate descriptive statistics and correlation matrix."""
    stats = df.describe().to_string()

    numeric_cols = df.select_dtypes(include="number").columns
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr().to_string()
        stats += "\n\n--- Correlation Matrix ---\n" + corr

    return stats
