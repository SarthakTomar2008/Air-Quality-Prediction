

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Air Quality Prediction System",
    page_icon="🌍",
    layout="wide"
)


# =========================================================
# 2. PROJECT PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "Models", "Best_Air_Quality_Model.pkl"
)

FEATURE_PATH = os.path.join(
    BASE_DIR, "Models", "feature_names.json"
)

EVALUATION_PATH = os.path.join(
    BASE_DIR, "Outputs", "model_evaluation_results.csv"
)

PREDICTIONS_PATH = os.path.join(
    BASE_DIR, "Outputs", "air_quality_predictions.csv"
)

TEMPLATE_PATH = os.path.join(
    BASE_DIR, "Outputs", "input_template.csv"
)


# =========================================================
# 3. LOAD TRAINED MODEL
# =========================================================

@st.cache_resource
def load_model(path):
    return joblib.load(path)


# =========================================================
# 4. LOAD FEATURE NAMES
# =========================================================

@st.cache_data
def load_feature_names(path):
    with open(path, "r") as file:
        features = json.load(file)

    if not isinstance(features, list) or len(features) == 0:
        raise ValueError("Feature names file must contain a non-empty list.")

    return features


# =========================================================
# 5. CHECK REQUIRED FILES
# =========================================================

if not os.path.exists(MODEL_PATH):
    st.error("Best_Air_Quality_Model.pkl was not found in the Models folder.")
    st.stop()

if not os.path.exists(FEATURE_PATH):
    st.error("feature_names.json was not found in the Models folder.")
    st.stop()


try:
    model = load_model(MODEL_PATH)
    feature_names = load_feature_names(FEATURE_PATH)

except Exception as error:
    st.error(f"Unable to load the model or features: {error}")
    st.stop()


# =========================================================
# 6. HELPER FUNCTIONS
# =========================================================

def load_csv_file(path):
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()

    return pd.DataFrame()


def get_numeric_column(data, possible_names):
    for name in possible_names:
        if name in data.columns:
            return pd.to_numeric(data[name], errors="coerce")

    return None


# =========================================================
# 7. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🌍 Air Quality System")

st.sidebar.write("Air Quality Prediction and Pollution Level Forecasting")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Make Predictions",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning Based Air Quality Prediction System"
)



# =========================================================
# INTERACTIVE DASHBOARD OVERVIEW
# =========================================================

if page == "Dashboard Overview":

    st.title("🌍 Air Quality Analytics Dashboard")

    st.caption(
        "Machine Learning Based PM2.5 Prediction and Pollution Monitoring"
    )

    # -----------------------------------------------------
    # LOAD DATA
    # -----------------------------------------------------

    evaluation_df = load_csv_file(EVALUATION_PATH)
    predictions_df = load_csv_file(PREDICTIONS_PATH)

    # -----------------------------------------------------
    # VALIDATE PREDICTION DATA
    # -----------------------------------------------------

    prediction_column = None

    for col in ["Predicted_PM2.5", "Prediction"]:
        if col in predictions_df.columns:
            prediction_column = col
            break

    if prediction_column is not None:

        predictions_df[prediction_column] = pd.to_numeric(
            predictions_df[prediction_column],
            errors="coerce"
        )

        predictions_df = predictions_df.dropna(
            subset=[prediction_column]
        )

    # -----------------------------------------------------
    # SIDEBAR FILTERS
    # -----------------------------------------------------

    st.sidebar.subheader("Dashboard Filters")

    if prediction_column is not None and not predictions_df.empty:

        min_value = float(
            predictions_df[prediction_column].min()
        )

        max_value = float(
            predictions_df[prediction_column].max()
        )

        if min_value < max_value:

            selected_range = st.sidebar.slider(
                "PM2.5 Prediction Range",
                min_value=min_value,
                max_value=max_value,
                value=(min_value, max_value)
            )

            filtered_df = predictions_df[
                predictions_df[prediction_column].between(
                    selected_range[0],
                    selected_range[1]
                )
            ].copy()

        else:

            filtered_df = predictions_df.copy()

            st.sidebar.info(
                "All predictions have the same value."
            )

    else:

        filtered_df = pd.DataFrame()

        st.sidebar.info(
            "Generate predictions to activate dashboard filters."
        )

    # -----------------------------------------------------
    # KPI METRICS
    # -----------------------------------------------------

    st.subheader("📊 Air Quality Statistics")

    total_predictions = len(filtered_df)

    if total_predictions > 0:

        values = filtered_df[prediction_column]

        average_pm25 = values.mean()
        maximum_pm25 = values.max()
        minimum_pm25 = values.min()

    else:

        average_pm25 = 0
        maximum_pm25 = 0
        minimum_pm25 = 0

    total_models = len(evaluation_df)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Predictions",
        total_predictions
    )

    col2.metric(
        "Average PM2.5",
        f"{average_pm25:.2f}"
    )

    col3.metric(
        "Maximum PM2.5",
        f"{maximum_pm25:.2f}"
    )

    col4.metric(
        "Models Evaluated",
        total_models
    )

    st.divider()

    # -----------------------------------------------------
    # PREDICTION TREND
    # -----------------------------------------------------

    st.subheader("📈 PM2.5 Prediction Trend")

    if not filtered_df.empty:

        trend_data = pd.DataFrame({
            "Sample": range(1, len(filtered_df) + 1),
            "PM2.5": filtered_df[prediction_column].values
        })

        st.line_chart(
            trend_data.set_index("Sample"),
            height=350,
            use_container_width=True
        )

    else:

        st.info(
            "No prediction data available for the selected range."
        )

    st.divider()

    # -----------------------------------------------------
    # TWO COLUMN ANALYTICS
    # -----------------------------------------------------

    left_col, right_col = st.columns(2)

    # -----------------------------------------------------
    # LEFT: POLLUTION DISTRIBUTION
    # -----------------------------------------------------

    with left_col:

        st.subheader("📊 Prediction Distribution")

        if not filtered_df.empty:

            histogram_data = pd.DataFrame({
                "PM2.5": filtered_df[prediction_column]
            })

            st.bar_chart(
                histogram_data["PM2.5"].value_counts(
                    bins=10,
                    sort=False
                ).sort_index(),
                height=300
            )

        else:

            st.info("No distribution data available.")

    # -----------------------------------------------------
    # RIGHT: MODEL PERFORMANCE
    # -----------------------------------------------------

    with right_col:

        st.subheader("🏆 Model Performance")

        if not evaluation_df.empty:

            st.dataframe(
                evaluation_df,
                use_container_width=True,
                height=300
            )

        else:

            st.info(
                "Model evaluation results are unavailable."
            )

    st.divider()

    # -----------------------------------------------------
    # MODEL R2 COMPARISON
    # -----------------------------------------------------

    st.subheader("📉 Model Accuracy Comparison")

    if not evaluation_df.empty:

        r2_column = next(
            (
                col for col in [
                    "R2",
                    "R2 Score",
                    "R²",
                    "R2_Score"
                ]
                if col in evaluation_df.columns
            ),
            None
        )

        model_column = next(
            (
                col for col in [
                    "Model",
                    "Model_Name",
                    "Algorithm"
                ]
                if col in evaluation_df.columns
            ),
            None
        )

        if r2_column and model_column:

            comparison_df = evaluation_df[
                [model_column, r2_column]
            ].copy()

            comparison_df[r2_column] = pd.to_numeric(
                comparison_df[r2_column],
                errors="coerce"
            )

            comparison_df = comparison_df.dropna()

            if not comparison_df.empty:

                st.bar_chart(
                    comparison_df.set_index(model_column),
                    height=300
                )

                best_model_row = comparison_df.loc[
                    comparison_df[r2_column].idxmax()
                ]

                st.success(
                    f"Best model by R²: "
                    f"{best_model_row[model_column]} "
                    f"({best_model_row[r2_column]:.4f})"
                )

            else:

                st.info("No valid R² values found.")

        else:

            st.info(
                "Model name or R² column was not found."
            )

    else:

        st.info("Model evaluation data is unavailable.")

    st.divider()

    # -----------------------------------------------------
    # RECENT PREDICTIONS
    # -----------------------------------------------------

    st.subheader("📋 Recent Prediction Records")

    if not filtered_df.empty:

        st.dataframe(
            filtered_df.tail(10),
            use_container_width=True
        )

    else:

        st.info("No prediction records available.")

    # -----------------------------------------------------
    # DOWNLOAD DASHBOARD DATA
    # -----------------------------------------------------

    st.divider()

    if not filtered_df.empty:

        st.download_button(
            label="📥 Download Filtered Dashboard Data",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_air_quality_predictions.csv",
            mime="text/csv"
        )

    st.caption(
        "Air Quality Prediction and Pollution Level Forecasting | "
        "Machine Learning Dashboard"
    )

# =========================================================
# 9. MAKE PREDICTIONS
# =========================================================

elif page == "Make Predictions":

    st.title("🔮 Make Air Quality Predictions")

    st.write(
        "Upload a CSV file containing the required engineered "
        "features to predict PM2.5 concentration."
    )

    st.divider()

    # Download input template

    st.subheader("📥 Input CSV Template")

    if os.path.exists(TEMPLATE_PATH):

        try:
            with open(TEMPLATE_PATH, "rb") as file:

                st.download_button(
                    label="Download Input Template",
                    data=file,
                    file_name="input_template.csv",
                    mime="text/csv"
                )

        except Exception as error:
            st.warning(f"Unable to read the input template: {error}")

    else:

        st.warning(
            "Input template was not found. A basic template "
            "will be generated for reference."
        )

        template_df = pd.DataFrame(
            columns=feature_names
        )

        st.download_button(
            label="Download Basic Input Template",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="input_template.csv",
            mime="text/csv"
        )

        st.caption(
            "The basic template contains column names only. "
            "It must be filled with valid feature values before prediction."
        )

    st.divider()

    # CSV upload

    st.subheader("📂 Upload Your CSV File")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        key="prediction_upload"
    )

    if uploaded_file is not None:

        try:

            input_df = pd.read_csv(uploaded_file)

            if input_df.empty:
                st.error("The uploaded CSV file is empty.")

            else:

                st.subheader("📄 Uploaded Data Preview")

                st.dataframe(
                    input_df.head(),
                    use_container_width=True
                )

                # Check required features

                missing_features = [
                    column
                    for column in feature_names
                    if column not in input_df.columns
                ]

                if missing_features:

                    st.error(
                        "Missing required features: "
                        + ", ".join(missing_features)
                    )

                    st.info(
                        "Download the input template and ensure "
                        "all required feature columns are included."
                    )

                else:

                    # Select features in training order

                    prediction_input = input_df[
                        feature_names
                    ].copy()

                    # Convert to numeric

                    prediction_input = prediction_input.apply(
                        pd.to_numeric,
                        errors="coerce"
                    )

                    # Validate values

                    if prediction_input.isnull().values.any():

                        st.error(
                            "Your CSV contains missing or non-numeric "
                            "feature values. Please correct them."
                        )

                    elif not np.isfinite(
                        prediction_input.to_numpy(dtype=float)
                    ).all():

                        st.error(
                            "Your CSV contains infinite or invalid values."
                        )

                    else:

                        # Generate predictions

                                               # Generate predictions
                        predictions = np.asarray(
                            model.predict(prediction_input)
                        ).reshape(-1)

                        # Diagnostic information
                        st.write(
                            "Number of uploaded rows:",
                            len(prediction_input)
                        )

                        st.write(
                            "Number of predictions:",
                            len(predictions)
                        )

                        st.write(
                            "Prediction values:",
                            predictions.tolist()
                        )

                        if len(predictions) != len(prediction_input):
                            raise ValueError(
                                "The number of predictions does not "
                                "match the number of uploaded rows."
                            )

                        if not np.isfinite(predictions).all():
                            raise ValueError(
                                "The model generated invalid prediction values."
                            )

                        # Create results

                        results = input_df.copy()

                        results["Predicted_PM2.5"] = predictions

                        # Success message

                        st.success(
                            "PM2.5 predictions generated successfully!"
                        )

                        # Display results

                        st.subheader("📊 Prediction Results")

                        st.dataframe(
                            results,
                            use_container_width=True
                        )

                        # Download results

                        csv_data = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            label="📥 Download Predictions",
                            data=csv_data,
                            file_name="air_quality_predictions.csv",
                            mime="text/csv"
                        )

                        # Prediction summary

                        st.divider()

                        st.subheader("📌 Prediction Summary")

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Total Predictions",
                            len(predictions)
                        )

                        col2.metric(
                            "Average PM2.5",
                            f"{predictions.mean():.2f}"
                        )

                        col3.metric(
                            "Maximum PM2.5",
                            f"{predictions.max():.2f}"
                        )

                        # Prediction trend

                        st.divider()

                        st.subheader("📈 PM2.5 Prediction Trend")

                        chart_data = pd.DataFrame({
                            "Prediction Sample": range(
                                1, len(predictions) + 1
                            ),
                            "Predicted PM2.5": predictions
                        })

                        st.line_chart(
                            chart_data.set_index(
                                "Prediction Sample"
                            ),
                            height=400
                        )

        except Exception as error:

            st.error(
                f"An error occurred while processing your file: {error}"
            )


# =========================================================
# 10. MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.title("🏆 Machine Learning Model Performance")

    st.write(
        "Compare the performance of the trained machine learning models."
    )

    evaluation_df = load_csv_file(EVALUATION_PATH)

    if evaluation_df.empty:

        st.warning(
            "Model evaluation results were not found. "
            "Check Outputs/model_evaluation_results.csv."
        )

    else:

        st.subheader("📊 Model Evaluation Results")

        st.dataframe(
            evaluation_df,
            use_container_width=True
        )

        # Detect R2 column

        r2_column = None

        for column in ["R2", "R2 Score", "R²", "R2_Score"]:
            if column in evaluation_df.columns:
                r2_column = column
                break

        if r2_column is not None:

            model_column = next(
                (
                    column for column in ["Model", "Model_Name", "Algorithm"]
                    if column in evaluation_df.columns
                ),
                None
            )

            if model_column is not None:

                chart_df = evaluation_df[
                    [model_column, r2_column]
                ].copy()

                chart_df[r2_column] = pd.to_numeric(
                    chart_df[r2_column],
                    errors="coerce"
                )

                chart_df = chart_df.dropna()

                st.divider()

                st.subheader("📈 R² Score Comparison")

                if not chart_df.empty:

                    st.bar_chart(
                        chart_df.set_index(model_column),
                        height=350
                    )

                # Best model

                if not chart_df.empty:

                    best_row = chart_df.loc[
                        chart_df[r2_column].idxmax()
                    ]

                    st.success(
                        f"Best model by R² score: "
                        f"{best_row[model_column]} "
                        f"({best_row[r2_column]:.4f})"
                    )

        else:

            st.info(
                "An R² score column was not found in the evaluation file."
            )


# =========================================================
# 11. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.subheader(
        "Air Quality Prediction and Pollution Level Forecasting"
    )

    st.write(
        """
        This project uses Machine Learning techniques to predict
        PM2.5 concentration based on air quality and environmental
        features.

        The system provides a simple interactive dashboard where
        users can upload CSV data, generate predictions, and
        examine model performance.
        """
    )

    st.divider()

    st.subheader("🎯 Project Objectives")

    st.markdown(
        """
        - Analyze air quality data.
        - Apply data preprocessing and feature engineering.
        - Train multiple Machine Learning regression models.
        - Compare model performance.
        - Predict PM2.5 concentration.
        - Display prediction results through an interactive dashboard.
        """
    )

    st.divider()

    st.subheader("🤖 Machine Learning Algorithms")

    st.markdown(
        """
        1. Linear Regression
        2. Random Forest Regression
        3. Gradient Boosting Regression
        4. XGBoost Regression
        """
    )

    st.divider()

    st.subheader("🛠️ Technologies Used")

    st.markdown(
        """
        - Python
        - Pandas and NumPy
        - Scikit-learn
        - XGBoost
        - Streamlit
        - Machine Learning
        """
    )

    st.divider()

    st.subheader("📌 Prediction Target")

    st.write(
        "PM2.5 (Fine Particulate Matter) concentration"
    )


# =========================================================
# 12. FOOTER
# =========================================================

st.sidebar.divider()

st.sidebar.caption(
    "Air Quality Prediction System | Machine Learning Project"
)

