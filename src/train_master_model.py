"""
Master Model Training Script
============================
Trains the "master" Random Forest classifier and RFE selector on ALL available data
and saves the resulting models to disk for use in the real-time API simulation.
"""

import os
import sys
import numpy as np
import joblib

# Ensure we can import from src
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_training import build_and_train_rfe_rf
from evaluate import _load_local_csv_data, _extract_features, set_eval_mode

def main():
    # Enforce 2-stage model classification (Wake vs Sleep)
    set_eval_mode("2-stage")
    print("=" * 60)
    print("  Sleep Classification — Master Model Training")
    print("=" * 60)

    # 1. Load data
    print("\n[1] Loading local data from data/ folder...")
    # Use 100 Hz as it's the target sampling rate across the codebase
    raw_subjects = _load_local_csv_data(fs=100)
    
    if not raw_subjects:
        print("[error] Could not load any local subject data. Check the data/ directory.")
        return

    # 2. Extract features
    print("\n[2] Feature Extraction ---")
    processed_subjects, feature_names = _extract_features(raw_subjects, fs_target=100)

    # 3. Concatenate all data into one master training set
    print("\n[3] Building master training dataset ---")
    train_Xs = [subj[0] for subj in processed_subjects]
    train_ys = [subj[1] for subj in processed_subjects]

    X_train_full = np.vstack(train_Xs)
    y_train_full = np.concatenate(train_ys)

    print(f"  Master dataset assembled: {X_train_full.shape[0]} total epochs.")

    # 4. Train RFE and Random Forest Model on all data
    print("\n[4] Training Master Model (GSCV-RF + RFE) ---")
    print("  (This may take several minutes depending on dataset size...)")
    best_rf, rfe, best_params = build_and_train_rfe_rf(
        X_train_full, y_train_full, n_features_to_select=10, cv_folds=5
    )

    # 5. Save the trained artifacts
    print("\n[5] Saving Model Artifacts to Disk ---")
    proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    models_dir = os.path.join(proj_root, "results", "models")
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(models_dir, "master_rf.joblib")
    rfe_path = os.path.join(models_dir, "master_rfe.joblib")

    joblib.dump(best_rf, model_path)
    joblib.dump(rfe, rfe_path)

    print(f"  ✅ Master model saved to: {model_path}")
    print(f"  ✅ Feature selector saved to: {rfe_path}")
    print("\nYou can now run the simulation API using:")
    print("  uvicorn src.api_simulation:app --reload")

if __name__ == "__main__":
    main()
