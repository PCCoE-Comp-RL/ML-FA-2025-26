# --- main.py (Located inside 'visuals' folder) ---
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import joblib

# --- Add parent directory to sys.path to find the 'utils' module ---
module_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')) # Go up one level to FA 2
if module_path not in sys.path:
    sys.path.append(module_path)

# Import custom utility functions from parent/utils
from utils.preprocessing import load_data, preprocess_pipeline, split_and_scale_data
from utils.model_helpers import train_classification_model, save_model, load_model

# Import evaluation metrics directly
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score
)

# --- Configuration (Using relative paths from 'visuals' for outputs, ABSOLUTE for data) ---
BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')) # FA 2 directory

# ******** UPDATED FILE PATH HERE ********
RAW_DATA_PATH = r"C:\Studies\Machine Learning\FA 2\data\listings (1).csv"
# *****************************************

VISUALS_SAVE_DIR = os.path.abspath(os.path.dirname(__file__)) # Current directory 'visuals'
REPORTS_SAVE_DIR = os.path.join(BASE_PATH, "reports")
MODELS_SAVE_DIR = os.path.join(BASE_PATH, "models")

# Model Training Config
MODEL_TYPE_TO_TRAIN = 'random_forest'
PERFORM_TUNING = True
TEST_SIZE = 0.2
RANDOM_STATE = 42
TARGET_COL = 'is_superhost'

# --- Helper Function for Saving Plots (Unchanged) ---
def save_plot(figure_or_axis, filename, phase_folder):
    """Saves a matplotlib figure/axis to the correct phase subfolder."""
    try:
        save_dir = os.path.join(VISUALS_SAVE_DIR, str(phase_folder))
        os.makedirs(save_dir, exist_ok=True) # Ensure folder exists
        filepath = os.path.join(save_dir, filename)
        if isinstance(figure_or_axis, plt.Axes): figure = figure_or_axis.figure
        else: figure = figure_or_axis
        figure.savefig(filepath, bbox_inches='tight')
        print(f"Plot saved to {filepath}")
        plt.close(figure)
    except Exception as e:
        print(f"Error saving plot {filename}: {e}")
        plt.close(figure_or_axis)

# --- Main Pipeline Function (Unchanged logic, uses updated RAW_DATA_PATH) ---
def run_pipeline():
    """Executes the full ML pipeline."""

    # Ensure output directories exist
    os.makedirs(VISUALS_SAVE_DIR, exist_ok=True)
    os.makedirs(REPORTS_SAVE_DIR, exist_ok=True)
    os.makedirs(MODELS_SAVE_DIR, exist_ok=True)
    for i in range(1, 5):
        os.makedirs(os.path.join(VISUALS_SAVE_DIR, str(i)), exist_ok=True)

    # === PHASE 1: Data Loading, Exploration & Preprocessing ===
    print("\n--- Phase 1: Data Loading & Preprocessing ---")
    df_raw = load_data(RAW_DATA_PATH) # Passes the corrected absolute path

    # Initial EDA Plots (Save to visuals/1/)
    if df_raw is not None:
        print("\n--- Generating Initial EDA Plots (Phase 1) ---")
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        sns.histplot(df_raw['price'].fillna(df_raw['price'].median()), bins=50, kde=True, ax=ax1)
        ax1.set_title('Distribution of Raw Price'); ax1.set_xlabel('Price'); ax1.set_ylabel('Frequency'); ax1.set_xlim(0, 1000)
        save_plot(fig1, "histogram_raw_price.png", phase_folder="1")

        fig2, ax2 = plt.subplots(figsize=(10, 8))
        sns.scatterplot(data=df_raw, x='longitude', y='latitude', hue='room_type', alpha=0.5, s=10, ax=ax2)
        ax2.set_title('Listing Locations by Room Type'); ax2.set_xlabel('Longitude'); ax2.set_ylabel('Latitude')
        ax2.legend(title='Room Type', bbox_to_anchor=(1.05, 1), loc='upper left')
        save_plot(fig2, "scatter_locations_by_roomtype.png", phase_folder="1")

    # Preprocess Data
    X, y, feature_names = preprocess_pipeline(df_raw)

    # Plot Target Distribution (Save to visuals/1/)
    if y is not None:
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        sns.countplot(x=y, ax=ax3)
        ax3.set_title(f'Distribution of Target Variable ({TARGET_COL})')
        ax3.set_xlabel(f'{TARGET_COL} (0: No, 1: Yes)'); ax3.set_ylabel('Count')
        save_plot(fig3, f"countplot_target_{TARGET_COL}.png", phase_folder="1")
        print("\nTarget Distribution:"); print(y.value_counts(normalize=True))

    # === PHASE 3: Classification Model Training ===
    print("\n--- Phase 3: Classification Model Training ---")
    if X is not None and y is not None:
        X_train, X_test, y_train, y_test, scaler = split_and_scale_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    else:
        print("Skipping training phases due to preprocessing errors.")
        X_train = None

    # Train Main Model
    main_model = None
    if X_train is not None:
        main_model = train_classification_model(X_train, y_train, model_type=MODEL_TYPE_TO_TRAIN, tune_params=PERFORM_TUNING, random_state=RANDOM_STATE)

    # Save Model
    if main_model:
        model_filename = f"{MODEL_TYPE_TO_TRAIN}_superhost_model"
        save_model(main_model, model_filename)

    # Feature Importance Plot (Save to visuals/3/)
    if main_model and MODEL_TYPE_TO_TRAIN in ['random_forest', 'decision_tree']:
        print("\n--- Generating Feature Importance Plot (Phase 3) ---")
        if hasattr(main_model, 'feature_importances_'):
            importances = main_model.feature_importances_
            feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
            fig4, ax4 = plt.subplots(figsize=(10, max(6, len(feat_imp) * 0.4)))
            sns.barplot(x=feat_imp.values, y=feat_imp.index, palette='viridis', ax=ax4)
            ax4.set_title(f'Feature Importance - {MODEL_TYPE_TO_TRAIN.replace("_", " ").title()}')
            ax4.set_xlabel('Importance Score'); ax4.set_ylabel('Feature')
            save_plot(fig4, f"feature_importance_{MODEL_TYPE_TO_TRAIN}.png", phase_folder="3")
        else:
            print(f"{MODEL_TYPE_TO_TRAIN} model does not have feature_importances_ attribute.")

    # === PHASE 4: Model Evaluation & Comparison ===
    print("\n--- Phase 4: Model Evaluation ---")
    all_metrics = []
    if main_model and X_test is not None:
        print(f"\n--- Evaluating Main Model: {MODEL_TYPE_TO_TRAIN.replace('_', ' ').title()} ---")
        y_pred = main_model.predict(X_test)

        # Calculate & Print Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        model_name_nice = MODEL_TYPE_TO_TRAIN.replace('_', ' ').title()
        metrics = {'model_name': model_name_nice, 'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1_score': f1}
        all_metrics.append(metrics)
        print(f"\nMetrics for {model_name_nice}:\n{pd.Series(metrics).to_string()}")
        print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

        # Save Metrics Report
        report_filename = f"{MODEL_TYPE_TO_TRAIN}_metrics.json"
        report_filepath = os.path.join(REPORTS_SAVE_DIR, report_filename)
        try:
            with open(report_filepath, 'w') as f: json.dump(metrics, f, indent=4)
            print(f"Metrics report saved to {report_filepath}")
        except Exception as e: print(f"Error saving metrics report: {e}")

        # Plot Confusion Matrix (Save to visuals/4/)
        cm = confusion_matrix(y_test, y_pred)
        fig5, ax5 = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Pred 0', 'Pred 1'], yticklabels=['Actual 0', 'Actual 1'], ax=ax5)
        ax5.set_title(f'Confusion Matrix - {model_name_nice}')
        ax5.set_ylabel('Actual Class'); ax5.set_xlabel('Predicted Class')
        cm_filename = f"confusion_matrix_{MODEL_TYPE_TO_TRAIN}.png"
        save_plot(fig5, cm_filename, phase_folder="4")

    # Optional: Train and evaluate comparison models
    comparison_model_types = ['decision_tree', 'naive_bayes', 'svm']
    if X_train is not None:
        for comp_model_type in comparison_model_types:
            if comp_model_type == MODEL_TYPE_TO_TRAIN: continue
            print(f"\n--- Training & Evaluating Comparison Model: {comp_model_type.replace('_', ' ').title()} ---")
            comp_model = train_classification_model(X_train, y_train, model_type=comp_model_type, tune_params=True, random_state=RANDOM_STATE)
            if comp_model:
                y_pred_comp = comp_model.predict(X_test)
                comp_model_name_nice = comp_model_type.replace('_', ' ').title()
                metrics_comp = {'model_name': comp_model_name_nice, 'accuracy': accuracy_score(y_test, y_pred_comp), 'precision': precision_score(y_test, y_pred_comp, zero_division=0), 'recall': recall_score(y_test, y_pred_comp, zero_division=0), 'f1_score': f1_score(y_test, y_pred_comp, zero_division=0)}
                all_metrics.append(metrics_comp)
                print(f"\nMetrics for {comp_model_name_nice}:\n{pd.Series(metrics_comp).to_string()}")
                print("\nClassification Report:\n", classification_report(y_test, y_pred_comp, zero_division=0))

                # Plot Confusion Matrix (Save to visuals/4/)
                cm_comp = confusion_matrix(y_test, y_pred_comp)
                fig_comp, ax_comp = plt.subplots(figsize=(8, 6))
                sns.heatmap(cm_comp, annot=True, fmt='d', cmap='Blues', xticklabels=['Pred 0', 'Pred 1'], yticklabels=['Actual 0', 'Actual 1'], ax=ax_comp)
                ax_comp.set_title(f'Confusion Matrix - {comp_model_name_nice}')
                ax_comp.set_ylabel('Actual Class'); ax_comp.set_xlabel('Predicted Class')
                comp_cm_filename = f"confusion_matrix_{comp_model_type}.png"
                save_plot(fig_comp, comp_cm_filename, phase_folder="4")

    # Create and Save Comparison Table (Save to reports/)
    if len(all_metrics) > 1:
        print("\n--- Model Comparison Summary ---")
        comparison_df = pd.DataFrame(all_metrics).sort_values(by='f1_score', ascending=False).reset_index(drop=True)
        print(comparison_df.to_string(index=False)) # Print to console
        comparison_filename = "model_comparison_summary.csv"
        comparison_filepath = os.path.join(REPORTS_SAVE_DIR, comparison_filename)
        try:
            comparison_df.to_csv(comparison_filepath, index=False)
            print(f"\nComparison summary saved to {comparison_filepath}")
        except Exception as e: print(f"Error saving comparison summary: {e}")

    print("\n--- Pipeline execution finished ---")

# --- Run the pipeline ---
if __name__ == "__main__":
    # Ensure matplotlib uses a non-interactive backend when run as a script
    # This prevents plots from trying to pop up in a GUI window
    import matplotlib
    matplotlib.use('Agg') # Use 'Agg' backend for saving figures without displaying

    run_pipeline()