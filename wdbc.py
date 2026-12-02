"""Data, training and evaluation for the WDBC threshold lab."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path(__file__).resolve().parent / "data" / "wdbc.data"
SEED = 67
MEASUREMENTS = (
    "radius", "texture", "perimeter", "area", "smoothness", "compactness",
    "concavity", "concave_points", "symmetry", "fractal_dimension",
)
FEATURES = [
    f"{measurement}_{summary}"
    for summary in ("mean", "se", "worst")
    for measurement in MEASUREMENTS
]


@dataclass
class Experiment:
    train_size: int
    truth: pd.Series
    scores: dict[str, pd.Series]
    feature_effects: dict[str, pd.Series]


@dataclass(frozen=True)
class Evaluation:
    tn: int
    fp: int
    fn: int
    tp: int
    sensitivity: float
    specificity: float
    f1: float
    auc: float


def load_dataset(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Keep the source ID as index only. Encode malignant (M) as 1."""
    raw = pd.read_csv(path, header=None)
    if raw.shape[1] != 2 + len(FEATURES):
        raise ValueError("The WDBC file must contain a sample ID, a diagnosis, and 30 measurements.")
    raw.columns = ["id", "diagnosis", *FEATURES]
    if raw["id"].isna().any() or raw["id"].duplicated().any():
        raise ValueError("Each sample must have a unique, nonempty ID.")
    raw = raw.set_index("id")
    if set(raw["diagnosis"]) != {"M", "B"}:
        raise ValueError("The expected diagnosis labels are M and B.")
    features = raw[FEATURES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("The measurements contain a missing or infinite value.")
    return features, raw["diagnosis"].eq("M").astype(int)


def train_models(
    features: pd.DataFrame,
    target: pd.Series,
    selected_features: list[str] | tuple[str, ...] | None = None,
) -> Experiment:
    """Fit each model once and retain its malignant-class score on the same test IDs."""
    if selected_features is None:
        selected_features = tuple(features.columns)
    selected_features = tuple(selected_features)
    unknown_features = [feature for feature in selected_features if feature not in features.columns]
    if unknown_features:
        raise ValueError(f"Unknown features: {', '.join(unknown_features)}")
    if not selected_features:
        raise ValueError("Select at least one feature.")

    features = features.loc[:, list(selected_features)]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.20, stratify=target, random_state=SEED,
    )
    models = {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED),
        ),
        "Random forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1),
    }
    scores = {}
    feature_effects = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        malignant_column = list(model.classes_).index(1)
        scores[name] = pd.Series(
            model.predict_proba(x_test)[:, malignant_column], index=x_test.index,
        )
        if name == "Logistic regression":
            coefficients = model.named_steps["logisticregression"].coef_[0]
            feature_effects[name] = pd.Series(
                coefficients / np.abs(coefficients).sum(),
                index=features.columns,
                name=name,
            )
        else:
            feature_effects[name] = pd.Series(
                model.feature_importances_,
                index=features.columns,
                name=name,
            )
    return Experiment(len(x_train), y_test, scores, feature_effects)


def evaluate(truth: pd.Series, scores: pd.Series, threshold: float) -> Evaluation:
    """A score equal to the threshold counts as positive, including at the endpoints."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("The threshold must be between 0 and 1, inclusive.")
    if not truth.index.equals(scores.index):
        raise ValueError("Scores and labels must refer to the same samples in the same order.")
    predicted = scores >= threshold
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(
        truth, predicted, labels=[0, 1],
    ).ravel())
    return Evaluation(
        tn=tn, fp=fp, fn=fn, tp=tp, sensitivity=tp / (tp + fn),
        specificity=tn / (tn + fp), f1=float(f1_score(truth, predicted, zero_division=0)),
        auc=float(roc_auc_score(truth, scores)),
    )
