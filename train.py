"""Train and export the LoanLens preprocessing + Logistic Regression pipeline."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "loan_approval_data.csv"
MODEL_PATH = BASE_DIR / "loanlens_model.joblib"

NUM_COLS = [
    "Applicant_Income",
    "Coapplicant_Income",
    "Age",
    "Dependents",
    "Existing_Loans",
    "Savings",
    "Collateral_Value",
    "Loan_Amount",
    "Loan_Term",
    "DTI_Ratio_sq",
    "Credit_Score_sq",
]
ORD_COLS = ["Education_Level"]
OHE_COLS = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category",
]


def add_squared_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create squared DTI_Ratio and Credit_Score features used by the linear model."""
    out = df.copy()
    out["DTI_Ratio_sq"] = out["DTI_Ratio"] ** 2
    out["Credit_Score_sq"] = out["Credit_Score"] ** 2
    return out


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="mean"), NUM_COLS),
        ("ord", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), ORD_COLS),
        ("ohe", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("enc", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
        ]), OHE_COLS),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def main() -> None:
    df = pd.read_csv(DATA_PATH).dropna(subset=["Loan_Approved"])
    df = add_squared_features(df)

    feature_cols = NUM_COLS + ORD_COLS + OHE_COLS
    X = df[feature_cols]
    y = (df["Loan_Approved"] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    eval_pipe = build_pipeline()
    eval_pipe.fit(X_train, y_train)
    y_pred = eval_pipe.predict(X_test)
    print(
        f"Holdout (n={len(y_test)}): "
        f"acc={accuracy_score(y_test, y_pred):.4f}, "
        f"prec={precision_score(y_test, y_pred):.4f}, "
        f"rec={recall_score(y_test, y_pred):.4f}, "
        f"f1={f1_score(y_test, y_pred):.4f}"
    )

    final_pipe = build_pipeline()
    final_pipe.fit(X, y)
    joblib.dump(final_pipe, MODEL_PATH)

    loaded = joblib.load(MODEL_PATH)
    sample_prob = loaded.predict_proba(X.iloc[[0]])[0, 1]
    assert 0.0 <= sample_prob <= 1.0
    print(f"Saved {MODEL_PATH} (smoke-test prob={sample_prob:.4f})")


if __name__ == "__main__":
    main()
