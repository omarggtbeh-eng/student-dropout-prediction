# Student Dropout Prediction

This project explores how well enrollment information and first-semester results predict whether a student will drop out, stay enrolled, or graduate. The Streamlit demo uses a saved Semester 1 soft-voting ensemble to show a predicted outcome and a probability for each class. It opens with a fictional student whose inputs you can edit.

## Model results

The deployed Semester 1 soft-voting ensemble achieved 76.69% cross-validation accuracy and 73.90% accuracy on the 885-student test split. Semester 1 logistic regression achieved 74.70% accuracy on the same split.

Logistic regression had the highest test accuracy of the three Semester 1 candidates. The same test split was reviewed multiple times during development, so these scores describe the comparison on that split.

The voting model achieved 0.6578 test macro-F1. It identified 204 of 284 students who dropped out (71.83% recall) and 54 of 159 who stayed enrolled (33.96% recall).

## Run the demo locally

Run the demo from the repository root in a Python 3.11 environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Select **Predict outcome** to score the example, or edit the inputs first. Categorical inputs use the numeric codes in the UCI dataset documentation.

## Project files

- `app.py` runs the Streamlit demo and derives the Semester 1 features introduced during training.
- `semester1_voting.joblib` contains the fitted ensemble, class encoder, and feature definitions used by the app.
- `code.ipynb` contains the full workflow. The **Final model and deployment** section fits the ensemble, checks the three engineered features, saves and reloads the bundle, and evaluates it on 885 students. To run it, install `jupyterlab`, `matplotlib`, `seaborn`, and `catboost` in the same environment and launch JupyterLab from the repository root.
- `data.csv` contains the source dataset.

## Dataset

Valentim Realinho, Mónica Vieira Martins, Jorge Machado, and Luís Baptista published the dataset through the UCI Machine Learning Repository in 2021 under CC BY 4.0. [Predict Students' Dropout and Academic Success](https://doi.org/10.24432/C5MC89) · [Dataset license](https://creativecommons.org/licenses/by/4.0/)
