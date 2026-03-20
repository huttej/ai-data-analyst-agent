import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score,
    accuracy_score,
    classification_report,
)
import numpy as np
import warnings

warnings.filterwarnings("ignore")


def auto_train_model(df: pd.DataFrame, target_col: str) -> dict:
    """
    Automatically detect task type (regression/classification) and train models.
    Returns a dict with task type, model results, and best model info.
    """
    df = df.copy().dropna(subset=[target_col])

    # Separate features and target
    y = df[target_col]
    X = df.drop(columns=[target_col])

    # Encode categorical features
    X = pd.get_dummies(X, drop_first=True)

    # Detect task type
    if y.dtype == "object" or y.nunique() <= 10:
        task_type = "classification"
        # Encode target if categorical
        if y.dtype == "object":
            y = y.astype("category").cat.codes
    else:
        task_type = "regression"

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = {}

    if task_type == "regression":
        # Linear Regression
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        lr_pred = lr.predict(X_test)
        results["Linear Regression"] = {
            "R² Score": round(r2_score(y_test, lr_pred), 4),
            "RMSE": round(float(np.sqrt(np.mean((y_test - lr_pred) ** 2))), 4),
        }

        # Random Forest Regressor
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)
        results["Random Forest Regressor"] = {
            "R² Score": round(r2_score(y_test, rf_pred), 4),
            "RMSE": round(float(np.sqrt(np.mean((y_test - rf_pred) ** 2))), 4),
        }

        # Determine best model
        best_model = max(results, key=lambda k: results[k]["R² Score"])

    else:
        # Logistic Regression
        logr = LogisticRegression(max_iter=1000, random_state=42)
        logr.fit(X_train, y_train)
        logr_pred = logr.predict(X_test)
        results["Logistic Regression"] = {
            "Accuracy": round(accuracy_score(y_test, logr_pred), 4),
            "Report": classification_report(y_test, logr_pred, output_dict=True),
        }

        # Random Forest Classifier
        rfc = RandomForestClassifier(n_estimators=100, random_state=42)
        rfc.fit(X_train, y_train)
        rfc_pred = rfc.predict(X_test)
        results["Random Forest Classifier"] = {
            "Accuracy": round(accuracy_score(y_test, rfc_pred), 4),
            "Report": classification_report(y_test, rfc_pred, output_dict=True),
        }

        best_model = max(results, key=lambda k: results[k]["Accuracy"])

    return {
        "task_type": task_type,
        "target_column": target_col,
        "features_used": list(X.columns),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "model_results": results,
        "best_model": best_model,
    }
