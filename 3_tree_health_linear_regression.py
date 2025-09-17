"""
This script links remote sensing-derived vegetation indices (VIs) to tree inventory health assessments.
It tries to fit a linear regression model.
"""

import geopandas as gpd
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import seaborn as sns
import matplotlib.pyplot as plt
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    # load data
    working_dir = Path("outputs_model")
    tree_shp = working_dir / "tree_points_with_VIs.gpkg"
    tree_points = gpd.read_file(tree_shp)
    # valid_conditions = ["Dead", "Critical", "Poor", "Fair", "Good"]
    valid_conditions = ["Dead", "Poor", "Fair", "Good"] # No "Critical" in 2025
    tree_points['Cond'] = pd.Categorical(tree_points['Cond'], categories=valid_conditions, ordered=True)
    logger.info(f"Cond: {tree_points['Cond'].unique()}")
    vi_cols = ['NDVI','GNDVI','EVI','VARI','SAVI','healthy_ratio']

    # 2. Check descriptive statistics of VIs per condition

    desc = tree_points.groupby('Cond')[vi_cols].describe()
    desc.to_csv(working_dir / "tree_VI_summary_by_condition.csv")

    for vi in vi_cols:
        plt.figure(figsize=(6,4))
        sns.boxplot(x='Cond', y=vi, data=tree_points, order=valid_conditions)
        plt.title(f"{vi} by Tree Condition")
        plt.savefig(working_dir / f"{vi} by Tree Condition.png")
        plt.close()

    # 3. Spearman correlation
    corrs = {}
    for vi in vi_cols:
        rho, pval = spearmanr(tree_points[vi], tree_points['condition'])
        corrs[vi] = rho
        print(f"{vi}: rho={rho:.3f}, p={pval:.3f}")

    # Plot
    sns.barplot(x=list(corrs.keys()), y=list(corrs.values()))
    plt.ylabel("Spearman rho with condition")
    plt.xticks(rotation=45)
    plt.title("Spearman correlation")
    plt.savefig(working_dir / "Spearman correlation.png")
    plt.close()

    # 4. feature importance

    from sklearn.ensemble import RandomForestRegressor

    rf = RandomForestRegressor(n_estimators=500, random_state=42)
    rf.fit(tree_points[vi_cols], tree_points['condition'])

    importances = rf.feature_importances_
    sns.barplot(x=vi_cols, y=importances)
    plt.title("Random Forest Feature Importance")
    plt.savefig(working_dir / f"Random Forest Feature Importance.png")
    plt.close()

    # Fit a regression model
    # fit_lr(tree_points)


def fit_lr(tree_points):
    # Linear Regression
    X = tree_points[vi_cols]
    y = tree_points['condition']

    model = LinearRegression()
    model.fit(X, y)
    tree_points['pred_health_index'] = model.predict(X)

    # Evaluate
    mae = mean_absolute_error(tree_points['condition'], tree_points['pred_health_index'])
    r2 = r2_score(tree_points['condition'], tree_points['pred_health_index'])
    logger.info(f"Linear Regression Tree Health Index -> MAE={mae:.2f}, R²={r2:.2f}")

    # Scatter plot predicted vs actual
    plt.scatter(tree_points['condition'], tree_points['pred_health_index'])
    plt.xlabel("Inventory Health Score")
    plt.ylabel("Predicted Health Index")
    plt.title("Predicted vs Inventory Tree Health")
    plt.show()

if __name__=="__main__":
    main()