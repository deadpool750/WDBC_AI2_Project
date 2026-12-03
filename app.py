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
SELECTED_FEATURES_STATE = "selected_feature_names"
MODEL_COLORS = {
    "Logistic regression": "#7C3AED",
    "Random forest": "#A855F7",
}
FEATURE_INFLUENCE_COLORS = {
    "Logistic regression": "#F97316",
    "Random forest": "#A855F7",
}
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
    "worst": "largest measured value; for this dataset, the most extreme observed value",
}


def feature_full_label(feature: str) -> str:
    measurement, summary = feature.rsplit("_", 1)
    measurement_name = measurement.replace("_", " ").replace("points", "points")
    summary_name = {
        "mean": "Mean",
        "se": "Standard Error",
        "worst": "Largest",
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


def format_delta(value: float, reference: float, *, percent: bool = False) -> str:
    change = value - reference
    difference = round(change * 100, 1) if percent else round(change, 3)
    if difference == 0:
        return "No change"
    arrow = "↑" if difference > 0 else "↓"
    magnitude = f"{abs(difference):.1f} pp" if percent else f"{abs(difference):.3f}"
    return f"{arrow} {magnitude}"


def display_matrix(result: Evaluation) -> None:
    cells = (
        ("TN", result.tn, "#EAF4EF", "#24734D"),
        ("FP", result.fp, "#FCEDEA", "#B5473F"),
        ("FN", result.fn, "#FCEDEA", "#B5473F"),
        ("TP", result.tp, "#EAF4EF", "#24734D"),
    )
    cell_html = "".join(
        f'<div style="aspect-ratio:1;display:flex;flex-direction:column;'
        f'align-items:center;justify-content:center;gap:8px;border-radius:10px;'
        f'background:{background};color:{color}">'
        f'<span style="font-size:14px;font-weight:700;letter-spacing:.04em">{label}</span>'
        f'<span style="font-size:32px;font-weight:700;line-height:1">{count}</span>'
        f"</div>"
        for label, count, background, color in cells
    )
    st.markdown(
        '<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));'
        f'gap:8px;max-width:360px;margin:0 auto">{cell_html}</div>',
        unsafe_allow_html=True,
    )


def feature_label(feature: str) -> str:
    measurement, summary = feature.rsplit("_", 1)
    summary_labels = {"mean": "Mean", "se": "Standard error", "worst": "Largest"}
    return f"{summary_labels[summary]} {measurement.replace('_', ' ')}"


def display_feature_effects(experiment: Experiment) -> None:
    with st.container(border=True):
        st.subheader("Feature influence")
        st.caption(
            "Logistic regression shows signed standardized coefficients, normalized within that model; "
            "positive values raise the malignant score. Random forest shows relative impurity importance. "
            "These model-specific measures are not directly comparable or causal, and do not change with threshold."
        )
        display_limit = st.radio(
            "Features shown",
            ("Top 10", "Top 15", "All features"),
            index=1,
            horizontal=True,
            key="feature_effect_limit",
        )
        limit = {"Top 10": 10, "Top 15": 15, "All features": len(FEATURES)}[display_limit]
        for column, (name, effects) in zip(st.columns(2), experiment.feature_effects.items()):
            ordered_features = effects.abs().nlargest(limit).sort_values().index
            values = effects.loc[ordered_features]
            with column:
                st.markdown(f"**{name}**")
                figure = go.Figure(
                    go.Bar(
                        x=values.to_list(),
                        y=[feature_label(feature) for feature in ordered_features],
                        orientation="h",
                        marker_color=FEATURE_INFLUENCE_COLORS[name],
                        hovertemplate="Feature: %{y}<br>Effect: %{x:.4f}<extra></extra>",
                    )
                )
                figure.update_layout(
                    height=max(330, 38 * len(values)),
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    font={"color": "#302A3D"},
                    margin={"l": 12, "r": 8, "t": 12, "b": 8},
                    xaxis_title=(
                        "Normalized standardized coefficient"
                        if name == "Logistic regression"
                        else "Relative impurity importance"
                    ),
                    yaxis_title=None,
                    showlegend=False,
                )
                figure.update_xaxes(showgrid=True, gridcolor="#E9E3F0", zeroline=True, zerolinecolor="#98A2AD")
                figure.update_yaxes(showgrid=False, automargin=True)
                st.plotly_chart(figure, width="stretch", config={"displayModeBar": "hover"})


def display_measurements(measurements: pd.DataFrame) -> None:
    with st.container(border=True):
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
            color_discrete_map={BENIGN: "#2E8B68", MALIGNANT: "#E76F61"},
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
            font={"color": "#302A3D"},
            legend={"title": "Recorded diagnosis", "orientation": "h", "y": 1.12, "x": 0},
            margin={"l": 8, "r": 8, "t": 28, "b": 8},
        )
        figure.update_xaxes(showgrid=True, gridcolor="#E9E3F0", zeroline=False)
        figure.update_yaxes(showgrid=True, gridcolor="#E9E3F0", zeroline=False)
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": "hover"})


def display_roc_curves(
    experiment: Experiment, results: dict[str, Evaluation], threshold: float,
) -> None:
    with st.container(border=True):
        st.subheader("ROC curves")
        st.caption(
            "Each chart shows model performance across thresholds. The marked point is the "
            "current operating threshold; the diagonal represents a random classifier."
        )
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
                        line={"color": MODEL_COLORS[name], "width": 2},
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
                    font={"color": "#302A3D"},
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
                    gridcolor="#E9E3F0",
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
                    gridcolor="#E9E3F0",
                    zeroline=False,
                )
                st.plotly_chart(figure, width="stretch", config={"displayModeBar": "hover"})


def toggle_selected_feature(feature: str) -> None:
    selected = set(st.session_state.get(SELECTED_FEATURES_STATE, []))
    if feature in selected:
        selected.remove(feature)
    else:
        selected.add(feature)
    st.session_state[SELECTED_FEATURES_STATE] = [
        item for item in FEATURES if item in selected
    ]


def feature_pill_label(feature: str) -> str:
    measurement, summary = feature.rsplit("_", 1)
    measurement_label = {
        "concave_points": "Concave pts",
        "fractal_dimension": "Fractal dim.",
    }.get(measurement, measurement.capitalize())
    summary_label = {"mean": "Mean", "se": "SE", "worst": "Largest"}[summary]
    return f"{measurement_label} · {summary_label}"


def main() -> None:
    st.title("WDBC Classification Lab")
    st.caption("Interactive comparison of breast cancer classification models.")
    st.html(
        "<style>"
        ".st-key-medical-disclaimer [data-testid=\"stAlertContainer\"]{"
        "background:#F3EEF6!important;border:1px solid #E3D9E9!important;"
        "color:#897796!important}"
        ".st-key-medical-disclaimer [data-testid=\"stAlert\"] p{color:#695B73!important}"
        ".st-key-medical-disclaimer [data-testid=\"stAlert\"] svg{"
        "color:#897796!important;fill:currentColor}"
        "</style>"
    )
    with st.container(key="medical-disclaimer"):
        st.info(
            "Educational use only. This application is not intended for clinical diagnosis."
        )
    with st.sidebar:
        st.header("Controls")
        st.subheader("Model features")
        if SELECTED_FEATURES_STATE not in st.session_state:
            st.session_state[SELECTED_FEATURES_STATE] = []
        select_all, reset = st.columns(2)
        if select_all.button("Select all", use_container_width=True):
            st.session_state[SELECTED_FEATURES_STATE] = list(FEATURES)
        if reset.button("Reset", use_container_width=True):
            st.session_state[SELECTED_FEATURES_STATE] = []
        st.markdown("**Features used by both classifiers**")
        st.html(
            "<style>"
            'div[class*="st-key-feature-pill-"] button{border-radius:999px;'
            "height:2.2rem;min-height:2.2rem;padding:0 .4rem;"
            "justify-content:center}"
            'div[class*="st-key-feature-pill-"] button p{font-size:.75rem;'
            "white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
            'div[class*="st-key-feature-pill-"] button[kind="primary"]{'
            "background:#E8E1ED!important;color:#5D4C69!important;"
            "border:1px solid #D4C9DC!important}"
            'div[class*="st-key-feature-pill-"] button[kind="primary"] p{'
            "color:#5D4C69!important}"
            'div[class*="st-key-feature-pill-"] button[kind="primary"]:hover{'
            "background:#DED4E5!important}"
            "@keyframes dismiss-pill-tooltip{0%,98%{opacity:1;visibility:visible}"
            "100%{opacity:0;visibility:hidden;pointer-events:none}}"
            '[role="tooltip"]{animation:dismiss-pill-tooltip 6s linear forwards}'
            "</style>"
        )
        selected = set(st.session_state[SELECTED_FEATURES_STATE])
        for index in range(0, len(FEATURES), 2):
            feature_columns = st.columns(2)
            for column, feature in zip(feature_columns, FEATURES[index:index + 2]):
                with column:
                    st.button(
                        feature_pill_label(feature),
                        key=f"feature-pill-{feature}",
                        help=f"{feature_full_label(feature)}: {feature_definition(feature)}",
                        type="primary" if feature in selected else "secondary",
                        use_container_width=True,
                        on_click=toggle_selected_feature,
                        args=(feature,),
                    )
        selected_features = st.session_state[SELECTED_FEATURES_STATE]
        st.caption(f"{len(selected_features)} of {len(FEATURES)} features selected.")
        threshold = st.slider(
            "Classification threshold",
            0.0,
            1.0,
            REFERENCE_THRESHOLD,
            step=0.01,
            help=(
                "Both models predict malignant when their score is at or above this threshold. "
                "A lower threshold can reduce missed malignant cases (FN) while increasing false alarms (FP)."
            ),
        )
        st.caption("Range: 0.00–1.00 · Default: 0.50")
    if not selected_features:
        st.sidebar.error("Select at least one feature.")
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
    with st.sidebar:
        st.divider()
        st.caption(
            f"Train/test split · {experiment.train_size}/{len(truth)} samples\n\n"
            f"Test set: {malignant_count} malignant · {len(truth) - malignant_count} benign"
        )
    results = {name: evaluate(truth, scores, threshold) for name, scores in experiment.scores.items()}
    reference = results if threshold == REFERENCE_THRESHOLD else {
        name: evaluate(truth, scores, REFERENCE_THRESHOLD) for name, scores in experiment.scores.items()
    }
    metric_definitions = (
        ("Sensitivity (M)", "sensitivity", True),
        ("Specificity (B)", "specificity", True),
        ("F1-score (M)", "f1", False),
        ("ROC-AUC", "auc", False),
    )
    with st.container(border=True):
        st.subheader("Model comparison")
        st.caption(
            f"Each metric shows its change from the default {REFERENCE_THRESHOLD:.2f} threshold. "
            "Sensitivity and specificity deltas are percentage points."
        )
        model_columns = st.columns(2)
        for column, (name, result) in zip(model_columns, results.items()):
            with column:
                st.markdown(f"**{name}**")
                kpi_columns = st.columns(2)
                for index, (label, attribute, is_percent) in enumerate(metric_definitions):
                    value = getattr(result, attribute)
                    baseline = getattr(reference[name], attribute)
                    with kpi_columns[index % 2]:
                        st.metric(
                            label,
                            f"{value:.1%}" if is_percent else f"{value:.3f}",
                            format_delta(value, baseline, percent=is_percent),
                            delta_color="off",
                            delta_arrow="off",
                        )

    with st.container(border=True):
        st.subheader("Confusion matrices")
        st.caption(
            f"Actual test-set counts (n = {len(truth)}). Rows are recorded diagnoses; "
            "columns are model predictions. Green indicates correct predictions; coral indicates errors."
        )
        matrix_columns = st.columns(2)
        for column, (name, result) in zip(matrix_columns, results.items()):
            with column:
                st.markdown(f"**{name}**")
                st.caption("TN and FP: actual benign · FN and TP: actual malignant")
                display_matrix(result)

    export_results = pd.DataFrame.from_dict(
        {
            name: {
                "Selected features": len(selected_features),
                "Selected feature names": "; ".join(
                    feature_full_label(feature) for feature in selected_features
                ),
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
    with st.sidebar:
        st.divider()
        st.download_button(
            "Download results as CSV",
            data=export_results.to_csv().encode("utf-8"),
            file_name="wdbc_model_results.csv",
            mime="text/csv",
            use_container_width=True,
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
