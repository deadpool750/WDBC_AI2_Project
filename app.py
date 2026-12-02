from math import isclose
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from wdbc import DATA_PATH, FEATURES, Evaluation, Experiment, evaluate, load_dataset, train_models


st.set_page_config(page_title="WDBC Classification Lab", layout="wide")

BENIGN = "Benign (B)"
MALIGNANT = "Malignant (M)"
REFERENCE_THRESHOLD = 0.50
FEATURE_DEFINITIONS = {
    "radius": "Mean distance from the center of the nucleus to its boundary.",
    "texture": "Variation in grayscale intensity inside the nucleus.",
    "perimeter": "Length of the nucleus boundary.",
    "area": "Area enclosed by the nucleus boundary.",
    "smoothness": "Local variation in nucleus boundary length.",
    "compactness": "Combines perimeter and area: perimeter squared divided by area.",
    "concavity": "Depth and extent of concave portions of the nucleus boundary.",
    "concave_points": "Number of concave portions visible on the nucleus boundary.",
    "symmetry": "Similarity of nucleus shape on opposite sides.",
    "fractal_dimension": "Measure of the nucleus boundary complexity.",
}
SUMMARY_DEFINITIONS = {
    "mean": "average value",
    "se": "standard error, an estimate of variability",
    "worst": "largest measured value; for this dataset, the most extreme/worst observed value",
}


def feature_full_label(feature: str) -> str:
    measurement, summary = feature.rsplit("_", 1)
    measurement_name = measurement.replace("_", " ").replace("points", "points")
    summary_name = {
        "mean": "Mean",
        "se": "Standard Error",
        "worst": "Worst",
    }[summary]
    return f"{measurement_name.capitalize()} ({summary_name})"


def feature_definition(feature: str) -> str:
    measurement, summary = feature.rsplit("_", 1)
    return (
        f"{FEATURE_DEFINITIONS[measurement]} "
        f"This field contains the {SUMMARY_DEFINITIONS[summary]}."
    )


@st.cache_data(show_spinner="Training both models…")
def run_experiment(
    path: str,
    data_version: int,
    selected_features: tuple[str, ...] = tuple(FEATURES),
) -> tuple[Experiment, pd.DataFrame]:
    # The modification time is part of the cache key when the local dataset changes.
    features, target = load_dataset(Path(path))
    measurements = features.assign(
        diagnosis=target.map({0: BENIGN, 1: MALIGNANT}),
    )
    return train_models(features, target, selected_features), measurements.reset_index()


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
    matrix = pd.DataFrame(
        [
            [f"{result.tn} · TN", f"{result.fp} · FP"],
            [f"{result.fn} · FN", f"{result.tp} · TP"],
        ],
        index=["Actual benign (B)", "Actual malignant (M)"],
        columns=["Predicted benign (B)", "Predicted malignant (M)"],
    )
    style = matrix.style.set_properties(**{"text-align": "center"})
    style = style.set_properties(
        subset=pd.IndexSlice[["Actual benign (B)"], ["Predicted benign (B)"]],
        **{"background-color": "#EAF2EE"},
    )
    style = style.set_properties(
        subset=pd.IndexSlice[["Actual benign (B)"], ["Predicted malignant (M)"]],
        **{"background-color": "#FBF3E6", "color": "#805A20"},
    )
    style = style.set_properties(
        subset=pd.IndexSlice[["Actual malignant (M)"], ["Predicted benign (B)"]],
        **{"background-color": "#F8EAEA", "color": "#8E3B3B", "font-weight": "bold"},
    )
    style = style.set_properties(
        subset=pd.IndexSlice[["Actual malignant (M)"], ["Predicted malignant (M)"]],
        **{"background-color": "#EAF2EE"},
    )
    st.table(style)


def feature_label(feature: str) -> str:
    measurement, summary = feature.rsplit("_", 1)
    summary_labels = {"mean": "Mean", "se": "Standard error", "worst": "Worst"}
    return f"{summary_labels[summary]} {measurement.replace('_', ' ')}"


def display_feature_effects(experiment: Experiment) -> None:
    st.subheader("Feature influence")
    st.caption(
        "Logistic regression shows signed standardized coefficients, normalized within that model; "
        "positive values raise the malignant score. Random forest shows relative impurity importance. "
        "These model-specific measures are not directly comparable or causal, and do not change with threshold."
    )
    colors = {"Logistic regression": "#315B78", "Random forest": "#4C8490"}
    for column, (name, effects) in zip(st.columns(2), experiment.feature_effects.items()):
        ordered_features = effects.abs().sort_values().index
        values = effects.loc[ordered_features]
        marker_colors = [
            "#C65D5D" if value >= 0 else "#315B78"
            for value in values
        ] if name == "Logistic regression" else colors[name]
        with column:
            st.markdown(f"**{name}**")
            figure = go.Figure(
                go.Bar(
                    x=values.to_list(),
                    y=[feature_label(feature) for feature in ordered_features],
                    orientation="h",
                    marker_color=marker_colors,
                    hovertemplate="Feature: %{y}<br>Effect: %{x:.4f}<extra></extra>",
                )
            )
            figure.update_layout(
                height=610,
                plot_bgcolor="white",
                paper_bgcolor="white",
                font={"color": "#263445"},
                margin={"l": 12, "r": 8, "t": 12, "b": 8},
                xaxis_title=(
                    "Normalized standardized coefficient"
                    if name == "Logistic regression"
                    else "Relative impurity importance"
                ),
                yaxis_title=None,
                showlegend=False,
            )
            figure.update_xaxes(showgrid=True, gridcolor="#E7EBF0", zeroline=True, zerolinecolor="#98A2AD")
            figure.update_yaxes(showgrid=False, automargin=True)
            st.plotly_chart(figure, width="stretch")


def display_measurements(measurements: pd.DataFrame) -> None:
    st.subheader("Measurements by diagnosis")
    feature_columns = st.columns(2)
    with feature_columns[0]:
        x_feature = st.selectbox(
            "Horizontal axis",
            FEATURES,
            index=FEATURES.index("radius_mean"),
            format_func=feature_label,
            key="measurement_x",
        )
    with feature_columns[1]:
        y_feature = st.selectbox(
            "Vertical axis",
            FEATURES,
            index=FEATURES.index("texture_mean"),
            format_func=feature_label,
            key="measurement_y",
        )
    st.caption(
        f"Each point represents one of the {len(measurements)} samples. "
        "Each point's position shows the selected measurements; color and shape show the recorded diagnosis. "
        "Overlap means these two measurements alone do not fully separate the classes. "
        "Hover for sample ID and exact values."
    )
    figure = px.scatter(
        measurements,
        x=x_feature,
        y=y_feature,
        color="diagnosis",
        symbol="diagnosis",
        color_discrete_map={BENIGN: "#4F9475", MALIGNANT: "#C65D5D"},
        symbol_map={BENIGN: "circle", MALIGNANT: "triangle-up"},
        labels={
            x_feature: feature_label(x_feature),
            y_feature: feature_label(y_feature),
            "diagnosis": "Recorded diagnosis",
        },
        hover_data={
            "id": True,
            x_feature: ":.2f",
            y_feature: ":.2f",
            "diagnosis": True,
        },
    )
    figure.update_traces(marker={"size": 8, "opacity": 0.75, "line": {"width": 0.4, "color": "white"}})
    figure.update_layout(
        height=390,
        plot_bgcolor="white",
        paper_bgcolor="white",
        font={"color": "#263445"},
        legend={"title": "Recorded diagnosis", "orientation": "h", "y": 1.12, "x": 0},
        margin={"l": 8, "r": 8, "t": 28, "b": 8},
    )
    figure.update_xaxes(showgrid=True, gridcolor="#E7EBF0", zeroline=False)
    figure.update_yaxes(showgrid=True, gridcolor="#E7EBF0", zeroline=False)
    st.plotly_chart(figure, width="stretch")


def display_roc_curves(
    experiment: Experiment, results: dict[str, Evaluation], threshold: float,
) -> None:
    st.subheader("ROC curves")
    st.caption(
        "Each chart shows model performance across thresholds. The marked point is the "
        "current operating threshold; the diagonal represents a random classifier."
    )
    colors = {"Logistic regression": "#315B78", "Random forest": "#4C8490"}
    for column, (name, scores) in zip(st.columns(2), experiment.scores.items()):
        false_positive_rate, true_positive_rate, _ = roc_curve(
            experiment.truth, scores, drop_intermediate=False,
        )
        result = results[name]
        selected_fpr = 1.0 - result.specificity
        selected_tpr = result.sensitivity
        selected_index = next(
            index
            for index, (false_rate, true_rate) in enumerate(zip(false_positive_rate, true_positive_rate))
            if isclose(float(false_rate), selected_fpr) and isclose(float(true_rate), selected_tpr)
        )
        with column:
            figure = go.Figure()
            figure.add_trace(
                go.Scatter(
                    x=false_positive_rate,
                    y=true_positive_rate,
                    mode="lines",
                    name=f"{name} (AUC = {result.auc:.3f})",
                    line={"color": colors[name], "width": 2},
                    hovertemplate="False-positive rate: %{x:.3f}<br>Sensitivity: %{y:.3f}<extra></extra>",
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random classifier",
                    line={"color": "#98A2AD", "width": 1, "dash": "dash"},
                    hoverinfo="skip",
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=false_positive_rate[:selected_index + 1],
                    y=true_positive_rate[:selected_index + 1],
                    mode="lines",
                    name="Path to operating point",
                    line={"color": "#D49A42", "width": 2},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=[selected_fpr],
                    y=[selected_tpr],
                    mode="markers",
                    name=f"Threshold {threshold:.2f}",
                    marker={"color": "#D49A42", "size": 10, "line": {"color": "white", "width": 1}},
                    customdata=[[threshold]],
                    hovertemplate=(
                        "Threshold: %{customdata[0]:.2f}<br>"
                        "False-positive rate: %{x:.3f}<br>Sensitivity: %{y:.3f}<extra></extra>"
                    ),
                )
            )
            figure.update_layout(
                height=350,
                plot_bgcolor="white",
                paper_bgcolor="white",
                font={"color": "#263445"},
                margin={"l": 8, "r": 8, "t": 20, "b": 8},
                legend={"orientation": "h", "y": -0.22, "x": 0},
            )
            figure.update_xaxes(
                title="False-positive rate (1 − specificity)",
                range=[-0.05, 1.05],
                autorange=False,
                tickmode="linear",
                tick0=0,
                dtick=0.2,
                showgrid=True,
                gridcolor="#E7EBF0",
                zeroline=False,
            )
            figure.update_yaxes(
                title="Sensitivity (true-positive rate)",
                range=[-0.05, 1.05],
                autorange=False,
                tickmode="linear",
                tick0=0,
                dtick=0.2,
                showgrid=True,
                gridcolor="#E7EBF0",
                zeroline=False,
            )
            st.plotly_chart(figure, width="stretch")


def main() -> None:
    st.title("WDBC Classification Lab")
    st.caption("Interactive comparison of breast cancer classification models.")
    st.write(
        "Educational use only. This application is not intended for clinical diagnosis."
    )
    st.subheader("Model features")
    selected_features = st.pills(
        "Features used by both classifiers",
        FEATURES,
        default=FEATURES,
        selection_mode="multi",
        format_func=feature_full_label,
        help="Choose the measurements used to train logistic regression and random forest.",
        width="stretch",
    )
    definitions_html = "".join(
        f'<span class="feature-definition" title="{feature_definition(feature)}">'
        f"{feature_full_label(feature)}</span>"
        for feature in FEATURES
    )
    st.html(
        '<style>'
        '.feature-definitions{display:flex;flex-wrap:wrap;gap:6px}'
        '.feature-definition{border:1px solid #dce3e8;border-radius:6px;padding:5px 8px;'
        'background:#f7f9fb;font-size:13px;cursor:help}'
        '</style>'
        f'<div class="feature-definitions">{definitions_html}</div>'
    )
    st.caption(
        f"{len(selected_features)} of {len(FEATURES)} features selected. "
        "The split and random seed remain unchanged."
    )
    st.caption(
        "**Mean** is the average value; **Standard Error** estimates variability; "
        "**Worst** is the largest/most extreme value measured for that feature."
    )
    if not selected_features:
        st.error("Select at least one feature.")
        st.stop()

    try:
        experiment, measurements = run_experiment(
            str(DATA_PATH),
            DATA_PATH.stat().st_mtime_ns,
            tuple(selected_features),
        )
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
    st.subheader("Classification threshold")
    threshold_control, threshold_note = st.columns([1.2, 1])
    with threshold_control:
        threshold = st.slider(
            "Decision threshold for malignant (M)",
            0.0,
            1.0,
            REFERENCE_THRESHOLD,
            step=0.01,
            help="Both models predict malignant when their score is at or above this threshold.",
        )
        st.caption("Range: 0.00–1.00 · Default: 0.50")
    with threshold_note:
        st.caption(
            "A lower threshold classifies more samples as malignant: this can reduce missed "
            "malignant cases (FN), while increasing false alarms (FP)."
        )
    results = {name: evaluate(truth, scores, threshold) for name, scores in experiment.scores.items()}
    reference = results if threshold == REFERENCE_THRESHOLD else {
        name: evaluate(truth, scores, REFERENCE_THRESHOLD) for name, scores in experiment.scores.items()
    }
    st.subheader("Model comparison")
    st.caption(
        f"Scores are shown as change from the reference threshold ({REFERENCE_THRESHOLD:.2f}) "
        "where applicable. Sensitivity and specificity changes are percentage points (pp)."
    )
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
        index=["Sensitivity (M)", "Specificity (B)", "F1-score (M)", "ROC-AUC"],
    )
    st.table(metrics)

    st.subheader("Confusion matrices")
    st.caption(
        f"Actual test-set counts (n = {len(truth)}). Rows are recorded diagnoses; "
        "columns are model predictions. False negatives are highlighted."
    )
    for column, (name, result) in zip(st.columns(2), results.items()):
        with column:
            st.markdown(f"**{name}**")
            display_matrix(result)

    st.subheader("Export results")
    st.caption("Download the current threshold, metrics and confusion-matrix counts for both models.")
    export_results = pd.DataFrame.from_dict(
        {
            name: {
                "Selected features": len(selected_features),
                "Threshold": threshold,
                "Sensitivity (M)": result.sensitivity,
                "Specificity (B)": result.specificity,
                "F1 (M)": result.f1,
                "ROC-AUC": result.auc,
                "TN": result.tn,
                "FP": result.fp,
                "FN": result.fn,
                "TP": result.tp,
            }
            for name, result in results.items()
        },
        orient="index",
    )
    export_results.index.name = "Model"
    st.download_button(
        "Download results as CSV",
        data=export_results.to_csv().encode("utf-8"),
        file_name="wdbc_model_results.csv",
        mime="text/csv",
    )

    display_roc_curves(experiment, results, threshold)

    with st.expander("How to read the results"):
        st.markdown(
            "- **False negative (FN)** — a malignant sample the model classified as benign.\n"
            "- **False positive (FP)** — a benign sample the model classified as malignant.\n"
            "- **Sensitivity** — the fraction of malignant samples correctly classified.\n"
            "- **Specificity** — the fraction of benign samples correctly classified.\n"
            "- **F1** — the harmonic mean of precision and sensitivity for the malignant class.\n"
            "- **ROC-AUC** — how well the model ranks malignant samples above benign samples."
        )

    display_feature_effects(experiment)
    display_measurements(measurements)
    with st.expander("Data, methods and limitations"):
        st.write(
            "The dataset contains 30 measurements derived from images of cell nuclei in breast aspirates. "
            "The original microscopy images are unavailable in the dataset. "
            f"Both models use the {len(selected_features)} selected measurements and the same stratified 80/20 split (random seed 67). "
            "Logistic regression scales features using the training set. "
            "The random forest uses 300 trees. Sample IDs are excluded from training."
        )
        st.write(
            "This lab is for education. Results come from one held-out test set. "
            "A threshold chosen after viewing these results needs evaluation on independent data. "
            "The app is unsuitable for clinical diagnosis."
        )
        st.markdown("[WDBC dataset at the UCI Machine Learning Repository](https://doi.org/10.24432/C5DW2B)")

    st.divider()
    st.caption(
        "Dataset: Wisconsin Diagnostic Breast Cancer, UCI Machine Learning Repository "
        "(DOI: 10.24432/C5DW2B). Educational use only; not for clinical diagnosis."
    )


if __name__ == "__main__":
    main()
