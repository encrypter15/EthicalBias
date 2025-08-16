# Ethical AI Bias Detection Tool

A Streamlit-based dashboard to analyze machine learning datasets and models for biases, such as gender or racial skews. It provides visualizations, explainable reports using SHAP, and mitigation suggestions using AIF360's reweighing technique. Users can upload a CSV dataset (e.g., Adult Income from Kaggle) to detect biases and download a mitigated dataset.

## Features
- **Dataset Analysis**: Upload a CSV file and select protected attributes (e.g., gender, race) and label columns (e.g., hired, income).
- **Bias Detection**: Computes bias metrics like Disparate Impact and Statistical Parity Difference using AIF360.
- **Visualizations**: Displays outcome distributions by protected attributes.
- **Explainability**: Generates SHAP summary plots to explain model predictions.
- **Mitigation**: Applies reweighing to mitigate detected biases and allows downloading the transformed dataset.
- **Error Handling**: Provides user-friendly error messages for invalid inputs or data issues.

## Tech Stack
- **Python**: Core programming language.
- **Pandas & NumPy**: Data handling and preprocessing.
- **Scikit-learn**: Model training and evaluation (Logistic Regression example).
- **SHAP**: Explainability for model predictions.
- **AIF360**: Bias detection and mitigation.
- **Streamlit**: Interactive web-based UI.
- **Matplotlib**: Visualization of outcome distributions.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Encrypter15/ethical-ai-bias-detection.git
   cd ethical-ai-bias-detection
