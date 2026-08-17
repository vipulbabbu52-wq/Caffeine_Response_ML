import streamlit as st
import pandas as pd
import joblib
import os


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Caffeine Response ML",
    page_icon="☕",
    layout="wide"
)


# =========================================================
# PATHS
# =========================================================

DATA_PATH = "data/caffeine_ml_synthetic_dataset_600.csv"

HR_MODEL_PATH = "models/heart_rate_model.pkl"
STRESS_MODEL_PATH = "models/stress_model.pkl"

RESULTS_DIR = "results"


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        opacity: 0.75;
        margin-bottom: 20px;
    }

    .result-card {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.25);
        text-align: center;
        margin-bottom: 15px;
    }

    .result-value {
        font-size: 30px;
        font-weight: 700;
    }

    .small-text {
        font-size: 14px;
        opacity: 0.7;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource
def load_models():

    hr_model = joblib.load(
        HR_MODEL_PATH
    )

    stress_model = joblib.load(
        STRESS_MODEL_PATH
    )

    return hr_model, stress_model


try:

    heart_rate_model, stress_model = load_models()

except Exception as e:

    st.error(
        "Could not load the trained models."
    )

    st.code(str(e))

    st.stop()


# =========================================================
# LOAD DATASET
# =========================================================

@st.cache_data
def load_dataset():

    return pd.read_csv(
        DATA_PATH
    )


try:

    df = load_dataset()

except Exception as e:

    st.error(
        "Could not load the dataset."
    )

    st.code(str(e))

    st.stop()


# =========================================================
# HELPER
# =========================================================

def load_csv(path):

    if os.path.exists(path):

        try:

            return pd.read_csv(path)

        except Exception:

            return None

    return None


# =========================================================
# LOAD RESULTS
# =========================================================

best_models = load_csv(
    f"{RESULTS_DIR}/best_models.csv"
)

hr_comparison = load_csv(
    f"{RESULTS_DIR}/heart_rate_model_comparison.csv"
)

stress_comparison = load_csv(
    f"{RESULTS_DIR}/stress_model_comparison.csv"
)

hr_metrics = load_csv(
    f"{RESULTS_DIR}/heart_rate_final_metrics.csv"
)

stress_metrics = load_csv(
    f"{RESULTS_DIR}/stress_final_metrics.csv"
)

stress_report = load_csv(
    f"{RESULTS_DIR}/stress_final_classification_report.csv"
)

hr_importance = load_csv(
    f"{RESULTS_DIR}/heart_rate_feature_importance.csv"
)

stress_importance = load_csv(
    f"{RESULTS_DIR}/stress_feature_importance.csv"
)

hr_predictions = load_csv(
    f"{RESULTS_DIR}/heart_rate_predictions.csv"
)

stress_predictions = load_csv(
    f"{RESULTS_DIR}/stress_predictions.csv"
)

# NEW — 5-FOLD CROSS-VALIDATION RESULTS

hr_cross_validation = load_csv(
    f"{RESULTS_DIR}/heart_rate_cross_validation.csv"
)

stress_cross_validation = load_csv(
    f"{RESULTS_DIR}/stress_cross_validation.csv"
)


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">☕ Caffeine Response ML</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Machine Learning Research System for Caffeine Response Analysis
    </div>
    """,
    unsafe_allow_html=True
)

st.write(
    """
    This research prototype uses machine learning to estimate
    post-caffeine heart rate and stress level using demographic,
    caffeine, lifestyle and baseline physiological variables.
    """
)


st.divider()


# =========================================================
# TABS
# =========================================================

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🔮 Prediction",
        "📊 Model Performance",
        "🧠 Feature Analysis",
        "📚 Research Results"
    ]
)


# =========================================================
# TAB 1 — PREDICTION
# =========================================================

with tab1:

    st.header(
        "🔮 Caffeine Response Prediction"
    )

    st.write(
        "Enter participant information to estimate the post-caffeine response."
    )


    # -----------------------------------------------------
    # INPUTS
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)


    with col1:

        st.subheader(
            "Participant"
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=22
        )

        gender = st.selectbox(
            "Gender",
            [
                "Male",
                "Female"
            ]
        )

        weight = st.number_input(
            "Weight (kg)",
            min_value=30.0,
            max_value=200.0,
            value=65.0,
            step=0.5
        )


    with col2:

        st.subheader(
            "Caffeine"
        )

        caffeine_amount = st.number_input(
            "Caffeine Amount (mg)",
            min_value=0.0,
            max_value=1000.0,
            value=120.0,
            step=5.0
        )

        caffeine_type = st.selectbox(
            "Caffeine Type",
            [
                "Coffee",
                "Tea",
                "Energy Drink",
                "Soft Drink",
                "Other"
            ]
        )

        time_after = st.number_input(
            "Time After Caffeine (min)",
            min_value=0.0,
            max_value=1440.0,
            value=60.0,
            step=5.0
        )


    with col3:

        st.subheader(
            "Lifestyle"
        )

        sleep_duration = st.number_input(
            "Sleep Duration (hours)",
            min_value=0.0,
            max_value=24.0,
            value=7.0,
            step=0.5
        )

        daily_caffeine = st.number_input(
            "Daily Caffeine Consumption (mg)",
            min_value=0.0,
            max_value=2000.0,
            value=200.0,
            step=10.0
        )

        physical_activity = st.selectbox(
            "Physical Activity",
            [
                "Low",
                "Moderate",
                "High"
            ]
        )


    st.divider()


    # -----------------------------------------------------
    # PHYSIOLOGICAL INPUTS
    # -----------------------------------------------------

    st.subheader(
        "Physiological Baseline"
    )


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        systolic = st.number_input(
            "Systolic BP (mmHg)",
            min_value=60.0,
            max_value=250.0,
            value=120.0
        )


    with col2:

        diastolic = st.number_input(
            "Diastolic BP (mmHg)",
            min_value=30.0,
            max_value=150.0,
            value=80.0
        )


    with col3:

        heart_rate_before = st.number_input(
            "Heart Rate Before (bpm)",
            min_value=30.0,
            max_value=200.0,
            value=72.0
        )


    with col4:

        stress_before = st.slider(
            "Stress Before (1–5)",
            min_value=1,
            max_value=5,
            value=2
        )


    st.divider()


    # -----------------------------------------------------
    # INPUT DATA
    # -----------------------------------------------------

    input_data = pd.DataFrame({

        "Age": [age],

        "Gender": [gender],

        "Weight_kg": [weight],

        "Caffeine_Amount_mg": [
            caffeine_amount
        ],

        "Caffeine_Type": [
            caffeine_type
        ],

        "Time_After_Caffeine_min": [
            time_after
        ],

        "Sleep_Duration_hr": [
            sleep_duration
        ],

        "Daily_Caffeine_Consumption_mg": [
            daily_caffeine
        ],

        "Physical_Activity": [
            physical_activity
        ],

        "Blood_Pressure_Systolic_mmHg": [
            systolic
        ],

        "Blood_Pressure_Diastolic_mmHg": [
            diastolic
        ],

        "Heart_Rate_Before_bpm": [
            heart_rate_before
        ],

        "Stress_Level_Before_1_5": [
            stress_before
        ]

    })


    # -----------------------------------------------------
    # PREDICT BUTTON
    # -----------------------------------------------------

    predict = st.button(
        "🔍 Predict Caffeine Response",
        use_container_width=True
    )


    if predict:

        predicted_hr = heart_rate_model.predict(
            input_data
        )[0]

        predicted_stress = stress_model.predict(
            input_data
        )[0]

        hr_change = (
            predicted_hr -
            heart_rate_before
        )

        stress_change = (
            predicted_stress -
            stress_before
        )


        # -------------------------------------------------
        # RESULTS
        # -------------------------------------------------

        st.success(
            "Prediction completed successfully."
        )


        st.header(
            "Prediction Results"
        )


        c1, c2, c3 = st.columns(3)


        with c1:

            st.metric(
                "Predicted Heart Rate",
                f"{predicted_hr:.2f} bpm",
                f"{hr_change:+.2f} bpm"
            )


        with c2:

            st.metric(
                "Predicted Stress Level",
                f"{int(predicted_stress)} / 5",
                f"{stress_change:+.0f}"
            )


        with c3:

            st.metric(
                "Caffeine Amount",
                f"{caffeine_amount:.0f} mg"
            )


        # -------------------------------------------------
        # BASELINE VS PREDICTED
        # -------------------------------------------------

        st.subheader(
            "Baseline vs Predicted"
        )


        comparison = pd.DataFrame({

            "Measurement": [
                "Heart Rate (bpm)",
                "Stress Level"
            ],

            "Before Caffeine": [
                heart_rate_before,
                stress_before
            ],

            "Predicted After Caffeine": [
                round(predicted_hr, 2),
                int(predicted_stress)
            ]

        })


        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )


        # -------------------------------------------------
        # INTERPRETATION
        # -------------------------------------------------

        st.subheader(
            "Model Interpretation"
        )


        if hr_change > 5:

            st.warning(
                "The model predicts a noticeable increase "
                "in heart rate compared with baseline."
            )

        elif hr_change > 0:

            st.info(
                "The model predicts a small increase "
                "in heart rate compared with baseline."
            )

        else:

            st.info(
                "The model does not predict an increase "
                "in heart rate compared with baseline."
            )


        st.write(
            f"""
            Predicted heart-rate change:
            **{hr_change:+.2f} bpm**
            """
        )

        st.write(
            f"""
            Predicted stress-level change:
            **{stress_change:+.0f}**
            """
        )


        # -------------------------------------------------
        # DOWNLOAD
        # -------------------------------------------------

        result_data = input_data.copy()


        result_data[
            "Predicted_Heart_Rate_bpm"
        ] = predicted_hr


        result_data[
            "Predicted_Stress_Level"
        ] = predicted_stress


        result_data[
            "Heart_Rate_Change_bpm"
        ] = hr_change


        result_data[
            "Stress_Level_Change"
        ] = stress_change


        csv_data = result_data.to_csv(
            index=False
        )


        st.download_button(
            "⬇️ Download Prediction Result",
            data=csv_data,
            file_name="caffeine_prediction_result.csv",
            mime="text/csv"
        )


        st.caption(
            "Research prototype only — predictions should not be interpreted "
            "as medical diagnosis or clinical advice."
        )


# =========================================================
# TAB 2 — MODEL PERFORMANCE
# =========================================================

with tab2:

    st.header(
        "📊 Model Performance Comparison"
    )


    # -----------------------------------------------------
    # SELECTED MODELS
    # -----------------------------------------------------

    st.subheader(
        "Selected Final Models"
    )


    if best_models is not None:

        st.dataframe(
            best_models.round(4),
            use_container_width=True,
            hide_index=True
        )


    # -----------------------------------------------------
    # HEART RATE
    # -----------------------------------------------------

    st.subheader(
        "❤️ Heart Rate Models"
    )


    if hr_comparison is not None:

        st.dataframe(
            hr_comparison.round(4),
            use_container_width=True,
            hide_index=True
        )


    # -----------------------------------------------------
    # STRESS
    # -----------------------------------------------------

    st.subheader(
        "🧠 Stress Models"
    )


    if stress_comparison is not None:

        st.dataframe(
            stress_comparison.round(4),
            use_container_width=True,
            hide_index=True
        )


    st.divider()


    # -----------------------------------------------------
    # FINAL METRICS
    # -----------------------------------------------------

    st.subheader(
        "Final Test-Set Performance"
    )


    col1, col2 = st.columns(2)


    with col1:

        st.markdown(
            "### ❤️ Heart Rate"
        )


        if hr_metrics is not None:

            st.dataframe(
                hr_metrics.round(4),
                use_container_width=True,
                hide_index=True
            )


        st.write(
            "**Final model:** Linear Regression"
        )


    with col2:

        st.markdown(
            "### 🧠 Stress Level"
        )


        if stress_metrics is not None:

            st.dataframe(
                stress_metrics.round(4),
                use_container_width=True,
                hide_index=True
            )


        st.write(
            "**Final model:** Logistic Regression"
        )


    # =====================================================
    # NEW — 5-FOLD CROSS VALIDATION
    # =====================================================

    st.divider()

    st.subheader(
        "🔄 5-Fold Cross-Validation"
    )

    st.write(
        """
        Five-fold cross-validation was performed to evaluate
        model performance across multiple train-validation splits.
        Results are reported as mean ± standard deviation.
        """
    )


    # -----------------------------------------------------
    # HEART RATE CROSS VALIDATION
    # -----------------------------------------------------

    st.markdown(
        "### ❤️ Heart Rate Cross-Validation"
    )


    if hr_cross_validation is not None:

        st.dataframe(
            hr_cross_validation.round(4),
            use_container_width=True,
            hide_index=True
        )


        best_hr_cv = hr_cross_validation.iloc[0]


        c1, c2, c3 = st.columns(3)


        with c1:

            st.metric(
                "Best CV Model",
                best_hr_cv["Model"]
            )


        with c2:

            st.metric(
                "CV RMSE",
                f"{best_hr_cv['RMSE_Mean']:.4f} ± "
                f"{best_hr_cv['RMSE_Std']:.4f}"
            )


        with c3:

            st.metric(
                "CV R²",
                f"{best_hr_cv['R2_Mean']:.4f} ± "
                f"{best_hr_cv['R2_Std']:.4f}"
            )


    else:

        st.info(
            "Heart-rate cross-validation results are not available."
        )


    # -----------------------------------------------------
    # STRESS CROSS VALIDATION
    # -----------------------------------------------------

    st.markdown(
        "### 🧠 Stress Level Cross-Validation"
    )


    if stress_cross_validation is not None:

        st.dataframe(
            stress_cross_validation.round(4),
            use_container_width=True,
            hide_index=True
        )


        best_stress_cv = stress_cross_validation.iloc[0]


        c1, c2, c3 = st.columns(3)


        with c1:

            st.metric(
                "Best CV Model",
                best_stress_cv["Model"]
            )


        with c2:

            st.metric(
                "CV Accuracy",
                f"{best_stress_cv['Accuracy_Mean']:.4f} ± "
                f"{best_stress_cv['Accuracy_Std']:.4f}"
            )


        with c3:

            st.metric(
                "CV F1 Score",
                f"{best_stress_cv['F1_Mean']:.4f} ± "
                f"{best_stress_cv['F1_Std']:.4f}"
            )


    else:

        st.info(
            "Stress-level cross-validation results are not available."
        )


    # -----------------------------------------------------
    # MODEL STABILITY
    # -----------------------------------------------------

    st.subheader(
        "📌 Model Stability"
    )


    st.success(
        """
        Five-fold cross-validation confirmed the same final
        model selections obtained from the original model
        comparison.

        ❤️ Heart Rate → Linear Regression

        🧠 Stress Level → Logistic Regression

        The consistency of model selection across the evaluation
        procedures provides additional support for the selected
        models within this dataset.
        """
    )


    # -----------------------------------------------------
    # PERFORMANCE IMAGES
    # -----------------------------------------------------

    st.divider()

    st.subheader(
        "Model Performance Visualizations"
    )


    col1, col2 = st.columns(2)


    with col1:

        path = (
            f"{RESULTS_DIR}/heart_rate_metrics.png"
        )

        if os.path.exists(path):

            st.image(
                path,
                caption="Heart Rate Model Performance"
            )


    with col2:

        path = (
            f"{RESULTS_DIR}/stress_metrics.png"
        )

        if os.path.exists(path):

            st.image(
                path,
                caption="Stress Level Model Performance"
            )


    # -----------------------------------------------------
    # ACTUAL VS PREDICTED
    # -----------------------------------------------------

    st.subheader(
        "Actual vs Predicted Heart Rate"
    )


    path = (
        f"{RESULTS_DIR}/heart_rate_actual_vs_predicted_research.png"
    )


    if os.path.exists(path):

        st.image(
            path,
            use_container_width=True
        )


# =========================================================
# TAB 3 — FEATURE ANALYSIS
# =========================================================

with tab3:

    st.header(
        "🧠 Feature Analysis"
    )


    st.write(
        """
        Permutation feature importance estimates how much the
        model's predictive performance changes when an individual
        feature is randomly shuffled.
        """
    )


    # -----------------------------------------------------
    # HEART RATE
    # -----------------------------------------------------

    st.subheader(
        "❤️ Heart Rate Feature Importance"
    )


    if hr_importance is not None:

        st.dataframe(
            hr_importance.round(6),
            use_container_width=True,
            hide_index=True
        )


        path = (
            f"{RESULTS_DIR}/heart_rate_feature_importance.png"
        )


        if os.path.exists(path):

            st.image(
                path,
                caption="Heart Rate Feature Importance",
                use_container_width=True
            )


        st.markdown(
            """
            **Top predictors in the current model:**

            1. Heart Rate Before Caffeine
            2. Caffeine Amount
            3. Time After Caffeine
            4. Stress Level Before Caffeine
            5. Daily Caffeine Consumption
            """
        )


    # -----------------------------------------------------
    # STRESS
    # -----------------------------------------------------

    st.divider()


    st.subheader(
        "🧠 Stress Level Feature Importance"
    )


    if stress_importance is not None:

        st.dataframe(
            stress_importance.round(6),
            use_container_width=True,
            hide_index=True
        )


        path = (
            f"{RESULTS_DIR}/stress_feature_importance.png"
        )


        if os.path.exists(path):

            st.image(
                path,
                caption="Stress Level Feature Importance",
                use_container_width=True
            )


        st.markdown(
            """
            **Top predictors in the current model:**

            1. Stress Level Before Caffeine
            2. Caffeine Amount
            3. Sleep Duration
            4. Blood Pressure Diastolic
            5. Time After Caffeine
            """
        )


    st.info(
        """
        Feature importance indicates predictive contribution.
        It does not establish that a feature causes the outcome.
        """
    )


# =========================================================
# TAB 4 — RESEARCH RESULTS
# =========================================================

with tab4:

    st.header(
        "📚 Research Results & Findings"
    )


    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    st.subheader(
        "Final Research Model Summary"
    )


    col1, col2 = st.columns(2)


    with col1:

        st.markdown(
            """
            ### ❤️ Heart Rate

            **Selected Model:** Linear Regression

            **MAE:** 3.043 bpm

            **RMSE:** 3.723 bpm

            **R²:** 0.717
            """
        )


    with col2:

        st.markdown(
            """
            ### 🧠 Stress Level

            **Selected Model:** Logistic Regression

            **Accuracy:** 62.5%

            **Precision:** 62.4%

            **Recall:** 62.5%

            **F1 Score:** 62.2%
            """
        )


    # -----------------------------------------------------
    # CROSS-VALIDATION SUMMARY
    # -----------------------------------------------------

    st.divider()

    st.subheader(
        "🔄 Cross-Validation Research Summary"
    )

    st.write(
        """
        The final models were additionally evaluated using
        stratified 5-fold cross-validation for stress classification
        and 5-fold cross-validation for heart-rate regression.
        """
    )


    col1, col2 = st.columns(2)


    with col1:

        st.markdown(
            """
            ### ❤️ Heart Rate

            **Best Model:** Linear Regression

            **CV RMSE:** 3.712 ± 0.254

            **CV R²:** 0.696 ± 0.045
            """
        )


    with col2:

        st.markdown(
            """
            ### 🧠 Stress Level

            **Best Model:** Logistic Regression

            **CV Accuracy:** 0.608 ± 0.039

            **CV F1 Score:** 0.606 ± 0.037
            """
        )


    st.info(
        """
        The same models remained the best-performing models
        during both the original model comparison and 5-fold
        cross-validation. This supports the consistency of the
        model selection within the current dataset.
        """
    )


    # -----------------------------------------------------
    # CONFUSION MATRIX
    # -----------------------------------------------------

    st.subheader(
        "Stress Level Confusion Matrix"
    )


    confusion_path = (
        f"{RESULTS_DIR}/stress_confusion_matrix.png"
    )


    if os.path.exists(confusion_path):

        st.image(
            confusion_path,
            width=700
        )


    # -----------------------------------------------------
    # CLASSIFICATION REPORT
    # -----------------------------------------------------

    if stress_report is not None:

        st.subheader(
            "Stress Classification Report"
        )

        st.dataframe(
            stress_report.round(4),
            use_container_width=True,
            hide_index=True
        )


    # -----------------------------------------------------
    # RESEARCH FINDINGS
    # -----------------------------------------------------

    st.divider()


    st.subheader(
        "Key Findings"
    )


    st.markdown(
        """
        **Finding 1 — Heart Rate**

        The Linear Regression model produced the best heart-rate
        prediction performance among the evaluated models.


        **Finding 2 — Caffeine Amount**

        Caffeine amount was one of the strongest predictors for both
        heart-rate and stress-level prediction in the current dataset.


        **Finding 3 — Baseline Measurements**

        Baseline heart rate was the strongest predictor for the
        post-caffeine heart-rate model, while baseline stress was
        the strongest predictor for the stress model.


        **Finding 4 — Lifestyle Variables**

        Sleep duration, daily caffeine consumption and time after
        caffeine contributed to the predictive models, although
        their relative importance was smaller than the baseline
        measurements in this dataset.


        **Finding 5 — Cross-Validation**

        Five-fold cross-validation selected the same models as the
        original model comparison: Linear Regression for heart-rate
        prediction and Logistic Regression for stress-level
        classification.
        """
    )


    # -----------------------------------------------------
    # LIMITATIONS
    # -----------------------------------------------------

    st.subheader(
        "Research Limitations"
    )


    st.warning(
        """
        The current dataset contains 600 synthetic records.
        Therefore, the model results demonstrate the feasibility
        of the machine-learning workflow but should not be treated
        as clinical validation.

        The observed relationships are predictive associations
        within this dataset and should not be interpreted as
        causal relationships.

        Validation using a larger, independently collected,
        real-world dataset would be required before making
        conclusions about general population or clinical
        performance.
        """
    )


    # -----------------------------------------------------
    # DATASET INFO
    # -----------------------------------------------------

    st.subheader(
        "Dataset Information"
    )


    c1, c2, c3 = st.columns(3)


    with c1:

        st.metric(
            "Records",
            len(df)
        )


    with c2:

        st.metric(
            "Variables",
            len(df.columns)
        )


    with c3:

        st.metric(
            "Missing Values",
            int(df.isna().sum().sum())
        )


    st.dataframe(
        df.head(20),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Caffeine Response ML Research Prototype | "
    "Python • Scikit-learn • Streamlit"
)