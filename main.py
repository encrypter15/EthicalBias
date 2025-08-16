# ethical_ai_bias_detection.py
# Developer: Encrypter15 (encrypter15@gmail.com)
# License: MIT
# Description: A Streamlit-based dashboard for detecting and mitigating biases in machine learning datasets and models. Supports CSV uploads, bias metrics via AIF360, SHAP explainability, and mitigation suggestions.
# Version: 1.0.0
# Recent Changes:
# - 1.0.0 (2025-08-16): Initial version with dataset analysis, bias metrics, SHAP visualizations, and reweighing mitigation.

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import shap
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric
from aif360.algorithms.preprocessing import Reweighing

# Streamlit Dashboard Title
st.title("Ethical AI Bias Detection Tool")

# Description
st.markdown("""
This tool analyzes machine learning datasets for biases, such as gender or racial skews.
Upload a CSV dataset (e.g., from Kaggle like the Adult Income dataset).
It will flag biases, provide visualizations, explainable reports, and mitigation suggestions.
""")

# File Uploader
uploaded_file = st.file_uploader("Upload your CSV dataset", type="csv")

if uploaded_file is not None:
    # Load Dataset
    df = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # Select Columns
    columns = df.columns.tolist()
    protected_attr = st.selectbox("Select protected attribute (e.g., 'gender' or 'race')", columns)
    label = st.selectbox("Select label column (e.g., 'hired' or 'income')", columns)

    if protected_attr and label:
        # Preprocess: Encode protected attribute and label if categorical
        le_protected = LabelEncoder()
        le_label = LabelEncoder()
        
        if df[protected_attr].dtype == 'object':
            df[protected_attr] = le_protected.fit_transform(df[protected_attr])
            st.write(f"Encoded {protected_attr} as numeric: {dict(zip(le_protected.classes_, le_protected.transform(le_protected.classes_)))}")
        
        if df[label].dtype == 'object':
            df[label] = le_label.fit_transform(df[label])
            st.write(f"Encoded {label} as numeric (assuming 1 is favorable): {dict(zip(le_label.classes_, le_label.transform(le_label.classes_)))}")

        # Assume 0 is privileged group, 1 is unprivileged (user can adjust in code if needed)
        privileged_groups = [{protected_attr: 0}]
        unprivileged_groups = [{protected_attr: 1}]

        # Prepare AIF360 Dataset
        try:
            dataset = BinaryLabelDataset(
                df=df,
                label_names=[label],
                protected_attribute_names=[protected_attr],
                favorable_label=1,  # Assuming 1 is positive outcome (e.g., hired)
                unfavorable_label=0
            )

            # Bias Metrics
            metric = BinaryLabelDatasetMetric(
                dataset,
                unprivileged_groups=unprivileged_groups,
                privileged_groups=privileged_groups
            )

            st.subheader("Bias Metrics on Dataset")
            disparate_impact = metric.disparate_impact()
            mean_difference = metric.mean_difference()
            st.write(f"Disparate Impact: {disparate_impact:.4f} (Ideal: 1.0; <0.8 indicates bias)")
            st.write(f"Statistical Parity Difference (Mean Difference): {mean_difference:.4f} (Ideal: 0)")

            # Visualization: Group-wise Outcome Distribution
            st.subheader("Visualization: Outcome Distribution by Protected Attribute")
            fig, ax = plt.subplots()
            df.groupby(protected_attr)[label].mean().plot(kind='bar', ax=ax)
            ax.set_ylabel('Mean Outcome (Favorable Rate)')
            ax.set_title(f'Favorable Outcome Rate by {protected_attr}')
            st.pyplot(fig)

            # Train a Sample Model (Logistic Regression)
            st.subheader("Model Analysis")
            features = [col for col in columns if col != label]
            X = df[features]
            y = df[label]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)
            accuracy = model.score(X_test, y_test)
            st.write(f"Model Accuracy: {accuracy:.4f}")

            # Explainability with SHAP
            st.subheader("Explainability: SHAP Summary Plot")
            explainer = shap.Explainer(model, X_train)
            shap_values = explainer(X_test)
            fig_shap = plt.figure()
            shap.summary_plot(shap_values, X_test, show=False)
            st.pyplot(fig_shap)

            # Mitigation Suggestions
            st.subheader("Mitigation Suggestions")
            if disparate_impact < 0.8 or abs(mean_difference) > 0.1:
                st.warning("Bias detected! Consider applying mitigation techniques.")
                
                # Apply Reweighing as Example Mitigation
                rw = Reweighing(unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
                dataset_transf = rw.fit_transform(dataset)
                
                metric_transf = BinaryLabelDatasetMetric(
                    dataset_transf,
                    unprivileged_groups=unprivileged_groups,
                    privileged_groups=privileged_groups
                )
                
                st.write(f"Disparate Impact after Reweighing: {metric_transf.disparate_impact():.4f}")
                st.write(f"Mean Difference after Reweighing: {metric_transf.mean_difference():.4f}")
                st.success("Reweighing applied. Retrain your model on the transformed dataset for fairer predictions.")
                
                # Export Transformed Dataset
                transformed_df = dataset_transf.convert_to_dataframe()[0]
                st.download_button(
                    label="Download Mitigated Dataset",
                    data=transformed_df.to_csv(index=False),
                    file_name="mitigated_dataset.csv",
                    mime="text/csv"
                )
            else:
                st.success("No significant bias detected based on thresholds.")

        except Exception as e:
            st.error(f"Error processing dataset: {str(e)}. Ensure columns are correctly selected and data is clean.")

# Footer
st.markdown("""
---
**Tips:** Start with public datasets like Adult Income from Kaggle. Expand by integrating more bias metrics or real-time auditing.
Built with Pandas, NumPy, Scikit-learn, SHAP, AIF360, and Streamlit.
""")
