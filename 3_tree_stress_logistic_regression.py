"""
This script links remote sensing-derived vegetation indices (VIs) to tree inventory health assessments.
It fits a logistic regression model between tree stress (0/1) and VIs.
"""

import geopandas as gpd
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    # --- Load data ---
    working_dir = Path("outputs_logistic")
    tree_polygons_path = working_dir / "tree_polygons.gpkg"
    tree_polygons = gpd.read_file(tree_polygons_path)
    tree_polygons["stress"] = pd.to_numeric(tree_polygons["stress"], errors="coerce")
    vi_cols = ['NDVI', 'GNDVI', 'EVI', 'VARI', 'SAVI', 'healthy_ratio']

    visualize_ndvi_vs_stress(tree_polygons, working_dir)

    # fit_logistic_regression(tree_polygons, vi_cols, working_dir)


def visualize_ndvi_vs_stress(tree_polygons, working_dir, ndvi_col="NDVI"):
    """
    Visualize NDVI distribution by stress status.
    """
    plt.figure(figsize=(8, 4))
    sns.kdeplot(
        data=tree_polygons, x=ndvi_col, hue="stress",
        common_norm=False, fill=True, alpha=0.5,
        palette={0: "green", 1: "red"}
    )
    plt.title(f"{ndvi_col} Distribution by Stress")
    plt.xlabel(ndvi_col)
    plt.ylabel("Density")
    plt.legend(title="Stress", labels=["Stressed (1)", "Not Stressed (0)"])
    plt.tight_layout()
    plt.savefig(working_dir / f"{ndvi_col}_stress_distribution.png", dpi=300)
    plt.close()

    # Boxplot for median and spread
    plt.figure(figsize=(5, 4))
    sns.boxplot(
        data=tree_polygons, x="stress", y=ndvi_col, 
        hue="stress", palette={0: "green", 1: "red"}
    )
    plt.xticks([0, 1], ["Not Stressed", "Stressed"])
    plt.title(f"{ndvi_col} vs. Stress (Boxplot)")
    plt.tight_layout()
    plt.savefig(working_dir / f"{ndvi_col}_stress_boxplot.png", dpi=300)
    plt.close()


def fit_logistic_regression(tree_polygons, vi_cols, working_dir):

    X = tree_polygons[vi_cols]
    y = tree_polygons['stress']

    # Train/test split (stratified for rare events)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    # Step 1: Feature selection with L1 penalty (LASSO)
    selector = LogisticRegression(
        penalty="l1", solver="liblinear", class_weight="balanced", max_iter=500, C=1.0
    )
    selector.fit(X_train, y_train)

    # Keep only non-zero features
    nonzero_mask = selector.coef_[0] != 0
    selected_features = [f for f, keep in zip(vi_cols, nonzero_mask) if keep]

    logger.info(f"Selected {len(selected_features)}/{len(vi_cols)} features: {selected_features}")


    # Step 2: Refit logistic regression on selected features (unpenalized) 
    X_train_sel, X_test_sel = X_train[selected_features], X_test[selected_features]
    model = LogisticRegression(
        class_weight="balanced", solver="liblinear", max_iter=500
    )
    model.fit(X_train_sel, y_train)


    # --- Model Summary (weights) ---
    coef_df = pd.DataFrame({
        "feature": selected_features,
        "coef": model.coef_[0],
        "odds_ratio": np.exp(model.coef_[0])
    }).sort_values("coef", ascending=False)
    coef_df.to_csv(working_dir / "logistic_regression_coefficients.csv", index=False)
    logger.info("Model coefficients:\n" + coef_df.to_string(index=False))

    # Get predicted probabilities
    y_prob = model.predict_proba(X_test_sel)[:, 1]

    # Evaluate with PR curve
    ap_score = average_precision_score(y_test, y_prob)
    precision, recall, thresholds = precision_recall_curve(y_test, y_prob)

    plt.figure(figsize=(6, 4))
    plt.plot(recall, precision, label=f"AP={ap_score:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.savefig(working_dir / "precision_recall_curve.png")
    plt.close()

    # --- Threshold tuning ---
    f1_scores = []
    for t in thresholds:
        y_pred_thresh = (y_prob >= t).astype(int)
        f1_scores.append(f1_score(y_test, y_pred_thresh))
    best_threshold = thresholds[np.argmax(f1_scores)]
    logger.info(f"Best threshold={best_threshold:.3f} (F1={max(f1_scores):.3f})")

    # Final classification at best threshold
    y_pred = (y_prob >= best_threshold).astype(int)

    logger.info("Classification report at optimal threshold:")
    print(classification_report(y_test, y_pred, digits=3))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[0, 1], yticklabels=[0, 1])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.savefig(working_dir / "confusion_matrix.png")
    plt.close()


if __name__ == "__main__":
    main()
