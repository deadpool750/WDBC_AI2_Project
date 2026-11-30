# Laboratorium klasyfikacji WDBC

Aplikacja na zajęcia AI2 pokazuje, jak próg decyzji zmienia liczbę przeoczonych zmian złośliwych i fałszywych alarmów. Regresja logistyczna i las losowy oceniają te same przypadki z Wisconsin Diagnostic Breast Cancer Dataset. Obok macierzy pomyłek można porównać czułość, swoistość, F1 i ROC-AUC.

## Uruchomienie w PyCharmie

W terminalu otwartym w katalogu repozytorium uruchom poniższe polecenia. Przykład dla Windows korzysta z interpretera istniejącego środowiska `.venv`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Jeżeli tworzysz środowisko od zera, wykonaj najpierw `py -3.13 -m venv .venv`. Na macOS lub Linuksie utwórz je poleceniem `python3.13 -m venv .venv` i w dalszych poleceniach użyj `.venv/bin/python`. Interfejs otwiera się pod adresem [localhost:8501](http://localhost:8501). Dane są już w repozytorium. Po instalacji zależności eksperyment działa lokalnie.

## Pierwszy eksperyment

Ustaw próg na **0,50** i odczytaj liczbę FN dla regresji logistycznej. Następnie przesuń suwak na **0,30**. W tym podziale liczba przeoczonych zmian maleje z 3 do 1, a liczba fałszywych alarmów pozostaje równa 1. W lesie losowym przy tej samej zmianie progu FN pozostaje równe 3, a FP wzrasta z 0 do 2.

Model zalicza próbkę do klasy złośliwej, gdy jej wynik osiąga lub przekracza próg. Przy progu 1,00 próbka z wynikiem dokładnie 1,00 wciąż może zostać zakwalifikowana jako złośliwa.

## Metoda i ograniczenia

- Etykieta dodatnia to zmiana złośliwa (`M = 1`), a ujemna to łagodna (`B = 0`). ID służy wyłącznie do powiązania wierszy. Model wykorzystuje 30 cech liczbowych.
- Oba modele korzystają z tego samego stratyfikowanego podziału. Spośród 569 obserwacji 455 służy do treningu i 114 do oceny. W części testowej znajdują się 42 zmiany złośliwe i 72 łagodne. Ziarno losowe wynosi 42.
- Regresja logistyczna korzysta z `StandardScaler` dopasowanego na danych treningowych. Las losowy ma 300 drzew. Suwak zmienia klasyfikację zapisanych wyników bez powtarzania treningu.
- Czułość to TP/(TP+FN), a swoistość to TN/(TN+FP). F1 uwzględnia precyzję i czułość klasy M. ROC-AUC wykorzystuje ciągłe wyniki i pozostaje stałe przy zmianie progu.
- To prototyp edukacyjny. Wyniki dotyczą jednego podziału WDBC. Próg wybrany podczas oglądania wyników wymaga oddzielnego zbioru do niezależnej oceny. Aplikacja nie służy do diagnozy klinicznej.

## Dane i licencja

Pliki `data/wdbc.data` i `data/wdbc.names` pochodzą bez zmian z archiwum Breast Cancer Wisconsin (Diagnostic). Autorzy według cytowania UCI: W. Wolberg, O. Mangasarian, N. Street i W. Street (1993). Licencja danych umożliwia ich ponowne wykorzystanie z podaniem źródła. [Rekord i cytowanie UCI](https://doi.org/10.24432/C5DW2B) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Testy i wkład drugiej osoby

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Testy obejmują kodowanie klasy M, powtarzalność, kierunek zmian FN i FP, progi graniczne i obsługę suwaka w Streamlit. Zadania do wykonania w kolejnych trzech commitach są opisane w [planie dla Gabriela](TEAMMATE.md).
