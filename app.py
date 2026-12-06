from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).with_name("semester1_voting.joblib")

# Fictional student for the editable demo. Categorical values use UCI codes.
EXAMPLE = {
    "Marital status": 1,
    "Application mode": 1,
    "Application order": 1,
    "Course": 9500,
    "Daytime/evening attendance": 1,
    "Previous qualification": 1,
    "Previous qualification (grade)": 132.0,
    "Nacionality": 1,
    "Mother's qualification": 1,
    "Father's qualification": 1,
    "Mother's occupation": 5,
    "Father's occupation": 7,
    "Admission grade": 135.0,
    "Displaced": 0,
    "Educational special needs": 0,
    "Debtor": 0,
    "Tuition fees up to date": 1,
    "Gender": 0,
    "Scholarship holder": 0,
    "Age at enrollment": 20,
    "International": 0,
    "Unemployment rate": 10.8,
    "Inflation rate": 1.4,
    "GDP": 1.74,
    "Curricular units 1st sem (credited)": 0,
    "Curricular units 1st sem (enrolled)": 6,
    "Curricular units 1st sem (evaluations)": 8,
    "Curricular units 1st sem (approved)": 5,
    "Curricular units 1st sem (grade)": 13.2,
    "Curricular units 1st sem (without evaluations)": 0,
}


def add_semester_1_features(data):
    prepared = data.copy()
    enrolled = prepared["Curricular units 1st sem (enrolled)"]
    approved = prepared["Curricular units 1st sem (approved)"]
    evaluations = prepared["Curricular units 1st sem (evaluations)"]
    denominator = enrolled.where(enrolled != 0)

    prepared["Pass_rate"] = (approved / denominator).fillna(0)
    prepared["Assessment_rate"] = (evaluations / denominator).fillna(0)
    prepared["No_assessments"] = (evaluations == 0).astype(int)
    return prepared


@st.cache_resource
def load_bundle(path, modified_at):
    return joblib.load(path)


def main():
    st.set_page_config(page_title="Student Outcome Explorer", layout="wide")
    st.title("Student Outcome Explorer")
    st.write("Compare predicted outcomes using information available after Semester 1.")
    st.caption("Portfolio demo · Soft-voting ensemble · Example values are fictional")

    if not MODEL_PATH.is_file():
        st.error("Place your saved semester1_voting.joblib beside this app file.")
        st.stop()

    try:
        bundle = load_bundle(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
    except Exception as error:
        st.error("The model could not load. Run this app in the same Python environment used to save the model.")
        st.exception(error)
        st.stop()

    inputs, results = st.columns([1.25, 1])
    with inputs:
        st.subheader("Student details")
        st.caption("Edit any value, then select Predict outcome. Use UCI codes for categorical fields.")
        with st.form("student"):
            fields = pd.DataFrame({
                "Feature": bundle["raw_columns"],
                "Value": [float(EXAMPLE.get(col, 0)) for col in bundle["raw_columns"]],
            })
            edited = st.data_editor(
                fields, hide_index=True, disabled=["Feature"], num_rows="fixed",
                column_config={"Value": st.column_config.NumberColumn(required=True)},
                height=475,
            )
            submitted = st.form_submit_button("Predict outcome", type="primary")

    with results:
        st.subheader("Outcome prediction")
        if not submitted:
            st.write("Select **Predict outcome** to score the example student.")
            return

        values = edited.set_index("Feature")["Value"]
        if not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all():
            st.error("Enter a finite number for every field.")
            return

        raw = values.to_frame().T[bundle["raw_columns"]]
        model_input = add_semester_1_features(raw)[bundle["model_columns"]]
        model = bundle["model"]
        encoder = bundle["label_encoder"]

        predicted = encoder.inverse_transform(model.predict(model_input))[0]
        labels = encoder.inverse_transform(model.classes_)
        probabilities = pd.Series(
            model.predict_proba(model_input)[0], index=labels, name="Probability"
        ).sort_values(ascending=False)

        st.metric("Predicted outcome", predicted)
        st.bar_chart(probabilities, horizontal=True, sort=False)
        for label, probability in probabilities.items():
            st.write(f"**{label}** · {probability:.1%}")


if __name__ == "__main__":
    main()
