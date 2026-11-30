# Zadania dla Gabriela

Zacznij od opublikowanej gałęzi `feature/wdbc-lab`. We własnym klonie wykonaj `git fetch origin` i `git switch -c feature/roc-export-workshop origin/feature/wdbc-lab`. Po zakończeniu wypchnij swoją gałąź i otwórz pull request do `feature/wdbc-lab`. Jeżeli baza będzie już scalona z `master`, zacznij od aktualnego `origin/master` i wybierz `master` jako gałąź docelową.

## 1. Pokaż, gdzie na krzywej ROC znajduje się wybrany próg

W `app.py` dodaj jeden wykres z obiema krzywymi ROC, legendą i punktem dla każdego modelu przy aktualnym progu. Skorzystaj z `sklearn.metrics.roc_curve(experiment.truth, scores)` i istniejących `experiment.scores`. Oś X to odsetek fałszywych alarmów (1 − swoistość), a oś Y to czułość. Punkt wyznacz z obiektu `Evaluation`.

**Gotowe, gdy** po zmianie progu z 0,30 na 0,70 punkty odpowiadają liczbom w tabeli, obie krzywe pozostają na miejscu, a trening się nie powtarza. Dodaj test sprawdzający położenie punktu dla znanej macierzy pomyłek.

Proponowany commit: `feat: add ROC curves with threshold markers`.

## 2. Dodaj eksport porównania do CSV

Pod tabelą wyników dodaj przycisk pobierania CSV. Dla każdego modelu zapisz nazwę, próg, liczbę przypadków testowych, TP, TN, FP, FN, czułość, swoistość, F1 i ROC-AUC. Zapisz wartości metryk jako liczby. Do budowy raportu wykorzystaj już obliczone `results`.

**Gotowe, gdy** pobrany plik ma nagłówek i dwa wiersze, a wartości TP, TN, FP i FN po zmianie suwaka zgadzają się z obydwoma macierzami. Dodaj test treści CSV dla jednego ustawienia progu.

Proponowany commit: `feat: export threshold comparison to CSV`.

## 3. Przetestuj ćwiczenie z osobą z grupy

Przygotuj `docs/cwiczenie.md`. Poproś osobę z grupy o porównanie obu modeli przy progach 0,30 i 0,70, wskazanie skutków dla FN i FP oraz zapisanie raportu. Zmierz czas od otwarcia aplikacji do poprawnego wskazania modelu z mniejszą liczbą FN przy 0,70. Do dokumentu dodaj polecenia, odpowiedzi kontrolne, rzeczywisty czas wykonania i jedną anonimową uwagę od uczestnika. Podlinkuj ćwiczenie w README.

**Gotowe, gdy** inna osoba może powtórzyć ćwiczenie, a tabela odpowiedzi zgadza się z eksportem. Jeśli pilotażu jeszcze nie było, oznacz czas jako oczekujący na pomiar.

Proponowany commit: `docs: add threshold workshop and pilot results`.
