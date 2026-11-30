# WDBC Classification Lab

This Streamlit lab compares logistic regression and random forest on the Wisconsin Diagnostic Breast Cancer dataset. Move the decision threshold to see how many malignant cases each model misses and how many benign cases it flags.

## Run locally

Open the project folder that contains `app.py` and `requirements.txt`. In PyCharm, choose **File → Open**, select that folder, and open the **Terminal** tab. If you use Windows Command Prompt and the project is on a different drive, use `cd /d "path-to-project"` with the actual folder path.

On **Windows**, run these commands in Command Prompt or PowerShell.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On **macOS or Linux**, run the following commands.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

The repository includes the dataset. After the first setup, only the last command is needed. Keep the terminal open while using the app. Press **Ctrl+C** in that terminal to stop it.

### Open the app in your browser

Open the **Local URL** (sometimes labeled **URL**) printed by Streamlit in the current terminal. Streamlit normally starts on port `8501`. If that port is busy, it tries another one. Each computer runs its own server, so its port can differ.

- **No browser tab opened?** Copy the full URL from the terminal into a browser on the same computer, including the port number.
- **The page keeps loading?** Press **Ctrl+C** in the terminal that started the app, then rerun the launch command and open the newly printed URL.
- **Need to pick a port?** For example, if `8503` is free, run `.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8503` on Windows or `.venv/bin/python -m streamlit run app.py --server.port 8503` on macOS or Linux. If that port is also busy, omit the option to let Streamlit choose.

## Explore the measurements

Each point represents one sample. The horizontal axis shows mean nucleus radius. The vertical axis shows mean texture, which measures variation in grayscale intensity. Circles and triangles distinguish the two recorded diagnoses. Hover over a point in the app to inspect its sample ID and measurements.

![Mean radius versus mean texture for all 569 WDBC samples, with circles for benign samples and triangles for malignant samples.](docs/wdbc-measurements.png)

## Try the threshold slider

Start at **0.50** and record the false negatives (FN) and false positives (FP). Lower the threshold to **0.30**. On this split, false negatives for logistic regression fall from 3 to 1, with one false positive at both thresholds. For random forest, false negatives stay at 3 and false positives rise from 0 to 2.

Both models predict malignant when their score reaches or exceeds the threshold. A score of exactly 1.00 therefore counts as malignant even at the highest threshold.

## Methods and limitations

- Malignant is the positive class (`M = 1`) and benign is the negative class (`B = 0`). The models use 30 numeric features. The sample ID identifies each row and is excluded from training.
- Both models use one stratified split with random seed 42. The training set contains 455 samples. The test set contains 114 samples, including 42 malignant and 72 benign.
- Logistic regression uses a `StandardScaler` fitted on the training set. The random forest uses 300 trees. Moving the slider applies the threshold to cached scores.
- Sensitivity is TP/(TP+FN) and specificity is TN/(TN+FP). F1 combines precision and sensitivity for the malignant class. ROC-AUC uses the continuous scores across thresholds.
- This is an educational prototype. A threshold selected on this test set needs evaluation on independent data before any claim about its performance on new cases. The app is unsuitable for clinical diagnosis.

## Data and license

The files `data/wdbc.data` and `data/wdbc.names` come from the Breast Cancer Wisconsin (Diagnostic) dataset by W. Wolberg, O. Mangasarian, N. Street and W. Street (1993). The dataset is available under the Creative Commons Attribution 4.0 license. [UCI dataset and citation](https://doi.org/10.24432/C5DW2B) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Tests and team exercises

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover class encoding, reproducibility, threshold behavior and the dashboard. [Gabriel’s workshop plan](TEAMMATE.md)
