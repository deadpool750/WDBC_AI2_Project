from pathlib import Path

import pandas as pd
import streamlit as st

from wdbc import DATA_PATH, Evaluation, Experiment, evaluate, load_dataset, train_models


st.set_page_config(page_title="WDBC · Laboratorium klasyfikacji", layout="wide")


@st.cache_data(show_spinner="Trwa uczenie obu modeli…")
def run_experiment(path: str, data_version: int) -> Experiment:
    # The modification time is part of the cache key when the local dataset changes.
    return train_models(*load_dataset(Path(path)))


def display_matrix(result: Evaluation) -> None:
    matrix = pd.DataFrame(
        [[result.tn, result.fp], [result.fn, result.tp]],
        index=["Łagodna (B)", "Złośliwa (M)"],
        columns=["Łagodna (B)", "Złośliwa (M)"],
    )
    matrix.index.name = "Rozpoznanie ↓ / Model →"
    style = matrix.style.set_properties(**{"text-align": "center"})
    for actual, predicted in (("Łagodna (B)", "Złośliwa (M)"), ("Złośliwa (M)", "Łagodna (B)")):
        style.set_properties(
            subset=pd.IndexSlice[[actual], [predicted]],
            **{"background-color": "#ffe6bf", "color": "#452900", "font-weight": "bold"},
        )
    st.table(style)


def main() -> None:
    st.title("Laboratorium klasyfikacji WDBC")
    st.write("Jak zmienia się liczba przeoczonych zmian złośliwych, gdy obniżasz próg decyzji?")
    try:
        experiment = run_experiment(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)
    except (OSError, ValueError) as error:
        st.error(f"Nie udało się wczytać danych WDBC. {error}")
        st.stop()

    truth = experiment.truth
    malignant_count = int(truth.sum())
    st.caption(
        f"Zbiór treningowy: {experiment.train_size} przypadków · "
        f"Zbiór testowy: {len(truth)} przypadków "
        f"({malignant_count} złośliwe, {len(truth) - malignant_count} łagodne)."
    )
    threshold = st.slider(
        "Próg decyzji dla klasy złośliwej (M)", 0.0, 1.0, 0.50, step=0.01,
        help="Wynik modelu równy progowi lub wyższy oznacza przewidywanie M. "
             "Ten sam próg obowiązuje dla obu modeli.",
    )
    results = {name: evaluate(truth, scores, threshold) for name, scores in experiment.scores.items()}
    st.subheader("Pomyłki na zbiorze testowym")
    st.caption("W macierzach wiersze oznaczają rozpoznanie ze zbioru WDBC, a kolumny przewidywanie modelu.")
    for column, (name, result) in zip(st.columns(2), results.items()):
        with column.container(border=True):
            st.markdown(f"**{name}**")
            missed, alarms = st.columns(2)
            missed.metric("Przeoczone złośliwe (FN)", result.fn)
            alarms.metric("Fałszywe alarmy (FP)", result.fp)
            display_matrix(result)

    st.subheader("Porównanie modeli")
    metrics = pd.DataFrame(
        {
            name: [f"{r.sensitivity:.1%}", f"{r.specificity:.1%}", f"{r.f1:.3f}", f"{r.auc:.3f}"]
            for name, r in results.items()
        },
        index=["Czułość (M)", "Swoistość (B)", "F1 (M)", "ROC-AUC"],
    )
    st.table(metrics)
    st.caption("ROC-AUC wykorzystuje wyniki modelu dla wszystkich progów, więc przesunięcie suwaka nie zmienia tej miary.")

    with st.expander("Jak odczytać wyniki?"):
        st.markdown(
            "- **FN** — zmiana złośliwa, którą model oznaczył jako łagodną.\n"
            "- **FP** — zmiana łagodna, którą model oznaczył jako złośliwą.\n"
            "- **Czułość** — odsetek rzeczywiście złośliwych zmian wykrytych przez model.\n"
            "- **Swoistość** — odsetek rzeczywiście łagodnych zmian poprawnie rozpoznanych przez model.\n"
            "- **F1** — średnia harmoniczna precyzji i czułości dla klasy M.\n"
            "- **ROC-AUC** — mierzy, jak dobrze model porządkuje zmiany złośliwe powyżej łagodnych według swojego wyniku."
        )
    with st.expander("Dane, metoda i ograniczenia"):
        st.write(
            "Modele korzystają z 30 cech jąder komórkowych. Podział 80/20 zachowuje proporcje klas "
            "(ziarno 42). Regresja logistyczna skaluje cechy na podstawie zbioru treningowego. "
            "Las losowy wykorzystuje 300 drzew. Identyfikator próbki pozostaje poza zestawem cech."
        )
        st.write(
            "To ćwiczenie edukacyjne. Wyniki pochodzą z jednego wydzielonego zbioru. "
            "Dobieranie progu po obejrzeniu tych wyników wymaga dalszej oceny na niezależnych danych. "
            "Aplikacja nie służy do diagnozowania pacjentów."
        )
        st.markdown("[WDBC w repozytorium UCI](https://doi.org/10.24432/C5DW2B)")


if __name__ == "__main__":
    main()
