from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "adult.data"
MODEL = ROOT / "models" / "income_model.joblib"
COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]
NUM = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CAT = ["workclass", "occupation"]


def prepare_data(path=DATA):
    """Load the UCI data and create a stratified 80/20 split."""
    df = pd.read_csv(path, names=COLUMNS, skipinitialspace=True, na_values="?")
    X = df[NUM + CAT]
    y = df["income"].str.strip().map({"<=50K": 0, ">50K": 1})
    if y.isna().any():
        raise ValueError("Unexpected income label")
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def train_model(X_train, y_train, *, c=1.0):
    """Fit preprocessing and logistic regression on training data only."""
    if c <= 0:
        raise ValueError("C must be positive")
    numerical = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        [("numeric", numerical, NUM), ("categorical", categorical, CAT)]
    )
    model = Pipeline(
        [
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(alpha=1.0 / c, max_iter=1000)),
        ]
    )
    return model.fit(X_train, y_train)


def evaluate_model(model, X_test, y_test):
    """Compute binary classification metrics on held-out data."""
    pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


def save_model(model, path=MODEL):
    """Save the full trained pipeline, including preprocessing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        pending = Path(file.name)
    try:
        joblib.dump(model, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def load_model(path=MODEL):
    """Load a trusted locally saved pipeline."""
    return joblib.load(path)


def predict_income(model, features):
    """Predict an income class and its probability using the trained pipeline."""
    row = pd.DataFrame([features], columns=NUM + CAT)
    label = int(model.predict(row)[0])
    return {
        "class": label,
        "income": ">50K" if label else "<=50K",
        "probability_over_50k": float(model.predict_proba(row)[0, 1]),
    }


def track_model(model, x_test, metrics, *, train_rows, run_name):
    """Keep metrics and preprocessing artifacts together in a local MLflow run."""
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("Adult Income")
    with mlflow.start_run(run_name=run_name) as run:
        classifier = model.named_steps["classifier"]
        mlflow.log_params(
            {
                "classifier": type(classifier).__name__,
                "alpha": classifier.alpha,
                "solver": classifier.solver,
                "train_rows": train_rows,
                "test_rows": len(x_test),
                "split_seed": 42,
            }
        )
        mlflow.log_metrics(
            {k: metrics[k] for k in ("accuracy", "precision", "recall", "f1")}
        )
        mlflow.log_dict(metrics, "evaluation.json")
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="skops",
            input_example=x_test.dropna().head(1),
            skops_trusted_types=["numpy.dtype"],
        )
        return run.info.run_id
