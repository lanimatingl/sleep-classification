"""
Model Training Module — Sleep Stage Classification
====================================================
Implements the paper's exact classification setup:
  1. Recursive Feature Elimination (RFE) → top 10 features
  2. Grid Search Cross-Validation Random Forest (GSCV-RF)
  3. SHAP TreeExplainer for explainability

Reference:
  Smarandache et al. (2025) — PPG-Based Sleep Stage Classification
  Using Pulse Wave Feature Fusion and Explainable AI
"""

import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, classification_report


# ─────────────────────────────────────────────────────────────
#  Core: RFE → GSCV-RF (Paper Setup)
# ─────────────────────────────────────────────────────────────
def build_and_train_rfe_rf(X_train, y_train, n_features_to_select=10, cv_folds=5):
    """
    Trains the paper's GSCV-RF classifier with RFE feature selection.

    Steps (as in paper):
      1. RFE with a base RF estimator → select top-10 features
      2. Grid Search CV over the final RF to find best hyperparameters

    Parameters
    ----------
    X_train : np.ndarray, shape (n_epochs, n_features)
    y_train : np.ndarray, shape (n_epochs,)   — integer class labels
    n_features_to_select : int  — number of top features (paper: 10)
    cv_folds : int              — cross-validation folds for GSCV (paper: 5)

    Returns
    -------
    best_rf     : trained RandomForestClassifier (on selected features)
    rfe         : fitted RFE selector (use .transform() to project new data)
    best_params : dict of best hyperparameters found by GridSearchCV
    """
    # ── Step 1: Recursive Feature Elimination ──
    base_rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
    rfe = RFE(estimator=base_rf, n_features_to_select=n_features_to_select, step=1)
    rfe.fit(X_train, y_train)

    X_train_sel = rfe.transform(X_train)  # shape: (n_epochs, n_features_to_select)
    print(f"[RFE] Selected {n_features_to_select} features from {X_train.shape[1]} total.")

    # ── Step 2: Grid Search CV on the RF classifier ──
    param_grid = {
        "n_estimators":    [50, 100, 200],
        "max_depth":       [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf":  [1, 2],
    }

    gscv_rf = GridSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
        param_grid,
        cv=cv_folds,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )
    gscv_rf.fit(X_train_sel, y_train)

    best_rf     = gscv_rf.best_estimator_
    best_params = gscv_rf.best_params_
    print(f"[GSCV-RF] Best params: {best_params}")
    print(f"[GSCV-RF] Best CV accuracy: {gscv_rf.best_score_:.4f}")

    return best_rf, rfe, best_params


# ─────────────────────────────────────────────────────────────
#  SHAP TreeExplainer (native RF support)
# ─────────────────────────────────────────────────────────────
def compute_shap_values(trained_rf, X_selected, feature_names_selected, max_background=200):
    """
    Applies SHAP TreeExplainer on the trained RF for real XAI.

    Parameters
    ----------
    trained_rf             : fitted RandomForestClassifier
    X_selected             : np.ndarray (n_samples, n_selected_features)
    feature_names_selected : list[str]  — names matching X_selected columns
    max_background         : max samples used as SHAP background (for speed)

    Returns
    -------
    shap_values : list of arrays, one per class, shape (n_samples, n_features)
    explainer   : shap.TreeExplainer instance
    """
    # Sub-sample background for speed on large test sets
    bg_size = min(max_background, X_selected.shape[0])
    background = X_selected[:bg_size]

    explainer   = shap.TreeExplainer(trained_rf, background)
    shap_values = explainer.shap_values(X_selected)  # list[n_classes] of (n, f)

    print(f"[SHAP] TreeExplainer computed on {X_selected.shape[0]} samples, "
          f"{X_selected.shape[1]} selected features.")
    return shap_values, explainer


# ─────────────────────────────────────────────────────────────
#  Convenience helpers
# ─────────────────────────────────────────────────────────────
def predict(trained_rf, rfe, X_test):
    """Project X_test through RFE then return predictions and probabilities."""
    X_sel = rfe.transform(X_test)
    y_pred  = trained_rf.predict(X_sel)
    y_proba = trained_rf.predict_proba(X_sel)      # (n, n_classes)
    return y_pred, y_proba, X_sel


def get_selected_feature_names(rfe, all_feature_names):
    """Return the feature names that RFE kept."""
    mask = rfe.support_
    return [name for name, keep in zip(all_feature_names, mask) if keep]
