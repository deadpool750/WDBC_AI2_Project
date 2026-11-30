from pathlib import Path

import pandas as pd
import streamlit as st

from wdbc import DATA_PATH, Evaluation, Experiment, evaluate, load_dataset, train_models


st.set_page_config(page_title="WDBC Classification Lab", layout="wide")

BENIGN = "Benign (B)"
MALIGNANT = "Malignant (M)"
REFERENCE_THRESHOLD = 0.50


@st.cache_data(show_spinner="Training both models…")
def run_experiment(path: str, data_version: int) -> tuple[Experiment, pd.DataFrame]:
    # The modification time is part of the cache key when the local dataset changes.
    features, target = load_dataset(Path(path))
    measurements = features[["radius_mean", "texture_mean"]].assign(
        diagnosis=target.map({0: BENIGN, 1: MALIGNANT}),
    )
    return train_models(features, target), measurements.reset_index()


def display_error_count(label: str, count: int, reference: int) -> None:
    change = count - reference
    st.metric(
        label, count, delta=f"{change:+d}" if change else "No change",
        delta_color="inverse" if change else "off",
        delta_arrow="auto" if change else "off",
    )


def format_score(value: float, reference: float, *, percent: bool = False) -> str:
    current = f"{value:.1%}" if percent else f"{value:.3f}"
    change = value - reference
    difference = round(change * 100, 1) if percent else round(change, 3)
    if difference == 0:
        return current
    arrow = "↑" if difference > 0 else "↓"
    magnitude = f"{abs(difference):.1f} pp" if percent else f"{abs(difference):.3f}"
    return f"{current} ({arrow} {magnitude})"


def display_matrix(result: Evaluation) -> None:
    labels = [BENIGN, MALIGNANT]
    matrix = pd.DataFrame(
        [[result.tn, result.fp], [result.fn, result.tp]],
        index=labels, columns=labels,
    )
    matrix.index.name = "Recorded ↓ / Predicted →"
    style = matrix.style.set_properties(**{"text-align": "center"})
    for actual, predicted in ((BENIGN, MALIGNANT), (MALIGNANT, BENIGN)):
        style.set_properties(
            subset=pd.IndexSlice[[actual], [predicted]],
            **{"background-color": "#ffe6bf", "color": "#452900", "font-weight": "bold"},
        )
    st.table(style)


def display_measurements(measurements: pd.DataFrame) -> None:
    st.subheader("Mean radius and texture by diagnosis")
    st.caption(
        f"Each point represents one of the {len(measurements)} samples in the full dataset. "
        "Radius describes nucleus size. Texture measures variation in grayscale intensity. "
        "Hover over a point to see its measurements."
    )
    radius = {"field": "radius_mean", "type": "quantitative", "title": "Mean radius"}
    texture = {"field": "texture_mean", "type": "quantitative", "title": "Mean texture"}
    diagnosis = {"field": "diagnosis", "type": "nominal", "title": "Recorded diagnosis"}
    classes = [BENIGN, MALIGNANT]
    st.vega_lite_chart(
        measurements,
        {
            "mark": {"type": "point", "filled": True, "opacity": 0.7, "size": 58},
            "encoding": {
                "x": {**radius, "scale": {"zero": False}},
                "y": {**texture, "scale": {"zero": False}},
                "color": {**diagnosis, "scale": {"domain": classes, "range": ["#237785", "#C45822"]}},
                "shape": {**diagnosis, "scale": {"domain": classes, "range": ["circle", "triangle-up"]}},
                "tooltip": [
                    {"field": "id", "type": "nominal", "title": "Sample ID"},
                    diagnosis, radius, texture,
                ],
            },
        },
        width="stretch", height=380,
    )


def main() -> None:
    st.title("WDBC Classification Lab")
    st.write("How many malignant samples does each model miss when you lower the decision threshold?")
    try:
        experiment, measurements = run_experiment(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)
    except OSError:
        st.error(f"Could not read the WDBC data file. Check that {DATA_PATH.name} is in the data folder.")
        st.stop()
    except ValueError as error:
        st.error(f"Could not load the WDBC dataset. {error}")
        st.stop()

    truth = experiment.truth
    malignant_count = int(truth.sum())
    st.caption(
        f"Training set: {experiment.train_size} samples · Test set: {len(truth)} samples "
        f"({malignant_count} malignant, {len(truth) - malignant_count} benign)."
    )
    threshold = st.slider(
        "Decision threshold for the malignant class (M)", 0.0, 1.0, REFERENCE_THRESHOLD, step=0.01,
        help="Both models predict malignant when their score is at or above this threshold.",
    )
    results = {name: evaluate(truth, scores, threshold) for name, scores in experiment.scores.items()}
    reference = results if threshold == REFERENCE_THRESHOLD else {
        name: evaluate(truth, scores, REFERENCE_THRESHOLD) for name, scores in experiment.scores.items()
    }
    st.subheader("Test set errors")
    st.caption(
        f"Arrows show the change from threshold {REFERENCE_THRESHOLD:.2f}. "
        "Green ↓ means fewer errors. Red ↑ means more errors."
    )
    for column, (name, result) in zip(st.columns(2), results.items()):
        with column.container(border=True):
            st.markdown(f"**{name}**")
            missed, alarms = st.columns(2)
            with missed:
                display_error_count("Missed malignant cases (FN)", result.fn, reference[name].fn)
            with alarms:
                display_error_count("False alarms (FP)", result.fp, reference[name].fp)
            display_matrix(result)
    st.caption("In each matrix, rows show the recorded diagnosis and columns show the prediction.")

    st.subheader("Model comparison")
    metrics = pd.DataFrame(
        {
            name: [
                format_score(r.sensitivity, reference[name].sensitivity, percent=True),
                format_score(r.specificity, reference[name].specificity, percent=True),
                format_score(r.f1, reference[name].f1),
                f"{r.auc:.3f}",
            ]
            for name, r in results.items()
        },
        index=["Sensitivity (M)", "Specificity (B)", "F1 (M)", "ROC-AUC"],
    )
    st.table(metrics)
    st.caption(
        f"Arrows show the change from {REFERENCE_THRESHOLD:.2f}. "
        "Sensitivity and specificity changes are in percentage points (pp). "
        "ROC-AUC uses scores across all thresholds, so it stays the same."
    )

    with st.expander("How to read the results"):
        st.markdown(
            "- **False negative (FN)** — a malignant sample the model classified as benign.\n"
            "- **False positive (FP)** — a benign sample the model classified as malignant.\n"
            "- **Sensitivity** — the fraction of malignant samples correctly classified.\n"
            "- **Specificity** — the fraction of benign samples correctly classified.\n"
            "- **F1** — the harmonic mean of precision and sensitivity for the malignant class.\n"
            "- **ROC-AUC** — how well the model ranks malignant samples above benign samples."
        )

    display_measurements(measurements)
    with st.expander("Data, methods and limitations"):
        st.write(
            "The dataset contains 30 measurements derived from images of cell nuclei in breast aspirates. "
            "The original microscopy images are unavailable in the dataset. "
            "Both models use the same stratified 80/20 split (random seed 42). "
            "Logistic regression scales features using the training set. "
            "The random forest uses 300 trees. Sample IDs are excluded from training."
        )
        st.write(
            "This lab is for education. Results come from one held-out test set. "
            "A threshold chosen after viewing these results needs evaluation on independent data. "
            "The app is unsuitable for clinical diagnosis."
        )
        st.markdown("[WDBC dataset at the UCI Machine Learning Repository](https://doi.org/10.24432/C5DW2B)")


if __name__ == "__main__":
    main()
