"""
NBA Draft Prediction Model

Predicts NBA player success (Win Shares) from college basketball statistics
using an ensemble of machine learning models with feature engineering,
cross-validation, and comprehensive evaluation.

Usage:
    python nba_draft_model.py --train_start 1990 --train_end 2015 \
                              --test_start 2015 --test_end 2020 \
                              --target ADVANCED_WS

Models included:
    - Ridge Regression (linear baseline)
    - Lasso Regression (with feature selection)
    - Decision Tree Regressor
    - Random Forest Regressor
    - Gradient Boosting Regressor
    - XGBoost Regressor
    - Stacking Ensemble (combines all above)
"""

import argparse
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

OUTPUT_DIR = "results"


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_data(start, end, target):
    """Load and return the cleaned merged dataset for a year range."""
    path = f"merged_{start}-{end}_cleaned.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run data_collection.py first:\n"
            f"  python data_collection.py {target} {start} {end}"
        )
    data = pd.read_csv(path)
    # Drop index columns that may have been saved
    for col in data.columns:
        if col.startswith("Unnamed"):
            data = data.drop(col, axis=1)
    return data


def prepare_features(data, target):
    """Split data into features (X), target (y), and player names."""
    drop_cols = [target, "player_name", "college", "position", "year"]
    drop_cols = [c for c in drop_cols if c in data.columns]

    y = data[target].values
    player_names = data["player_name"] if "player_name" in data.columns else None
    X = data.drop(drop_cols, axis=1)

    return X, y, player_names


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def engineer_features(X_train, X_test):
    """Add engineered features to improve model performance.

    Creates interaction features and ratio features from the raw
    college basketball statistics.
    """
    X_train = X_train.copy()
    X_test = X_test.copy()

    # Efficiency ratios (guard against division by zero)
    for df in [X_train, X_test]:
        if "field_goal_attempts" in df.columns and "field_goals" in df.columns:
            df["fg_efficiency"] = df["field_goals"] / df["field_goal_attempts"].replace(0, np.nan)

        if "three_point_field_goal_attempts" in df.columns and "three_point_field_goals" in df.columns:
            df["three_pt_efficiency"] = (
                df["three_point_field_goals"]
                / df["three_point_field_goal_attempts"].replace(0, np.nan)
            )

        if "free_throws" in df.columns and "free_throw_percentage" in df.columns:
            df["ft_volume_score"] = df["free_throws"] * df["free_throw_percentage"]

        if "points" in df.columns and "minutes_played" in df.columns:
            df["points_per_minute"] = df["points"] / df["minutes_played"].replace(0, np.nan)

        if "assists" in df.columns and "turnovers" in df.columns:
            df["ast_to_ratio"] = df["assists"] / df["turnovers"].replace(0, np.nan)

        if "rebounds" in df.columns and "minutes_played" in df.columns:
            df["rebounds_per_minute"] = df["rebounds"] / df["minutes_played"].replace(0, np.nan)

        if "steals" in df.columns and "blocks" in df.columns:
            df["defensive_impact"] = df["steals"] + df["blocks"]

        if "points" in df.columns and "rebounds" in df.columns and "assists" in df.columns:
            df["total_contribution"] = df["points"] + df["rebounds"] + df["assists"]

    # Fill any NaN/inf from division
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)
    X_train = X_train.fillna(X_train.median())
    X_test = X_test.fillna(X_train.median())  # use train median to avoid leakage

    return X_train, X_test


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def get_models():
    """Return a dictionary of model name -> (model, param_grid) pairs."""
    models = {
        "Ridge": (
            Ridge(),
            {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        ),
        "Lasso": (
            Lasso(max_iter=10000),
            {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        ),
        "DecisionTree": (
            DecisionTreeRegressor(random_state=42),
            {
                "max_depth": [3, 5, 8, 12, 15],
                "min_samples_leaf": [2, 5, 10, 20],
                "min_samples_split": [2, 5, 10],
            },
        ),
        "RandomForest": (
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {
                "n_estimators": [50, 100, 200],
                "max_depth": [5, 10, 20, None],
                "min_samples_leaf": [2, 5, 10],
                "min_samples_split": [2, 5, 10],
            },
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=42),
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [3, 5, 8],
                "learning_rate": [0.01, 0.05, 0.1],
                "subsample": [0.8, 1.0],
                "min_samples_leaf": [2, 5, 10],
            },
        ),
        "XGBoost": (
            XGBRegressor(random_state=42, n_jobs=-1, verbosity=0),
            {
                "n_estimators": [100, 200],
                "max_depth": [3, 5, 8],
                "learning_rate": [0.01, 0.05, 0.1],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
                "reg_alpha": [0, 1.0],
            },
        ),
    }
    return models


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train_and_evaluate(X_train, y_train, X_test, y_test, player_names_test, target):
    """Train all models with hyperparameter tuning and evaluate on test set."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    models = get_models()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    fitted_models = {}
    scaler = StandardScaler()

    # Scale features for linear models
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("=" * 70)
    print(f"Training models to predict: {target}")
    print(f"Training samples: {len(y_train)}, Test samples: {len(y_test)}")
    print(f"Features: {X_train.shape[1]}")
    print("=" * 70)

    for name, (model, param_grid) in models.items():
        print(f"\n--- {name} ---")

        # Use scaled data for linear models
        use_scaled = name in ("Ridge", "Lasso")
        X_tr = X_train_scaled if use_scaled else X_train.values
        X_te = X_test_scaled if use_scaled else X_test.values

        # Grid search with cross-validation
        grid = GridSearchCV(
            model, param_grid, cv=cv, scoring="neg_mean_squared_error",
            n_jobs=-1, verbose=0
        )
        grid.fit(X_tr, y_train)
        best_model = grid.best_estimator_

        # Cross-validation scores on training data
        cv_scores = cross_val_score(
            best_model, X_tr, y_train, cv=cv,
            scoring="neg_mean_squared_error"
        )
        cv_rmse = np.sqrt(-cv_scores.mean())

        # Predictions
        y_pred_train = best_model.predict(X_tr)
        y_pred_test = best_model.predict(X_te)

        # Metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        test_mae = mean_absolute_error(y_test, y_pred_test)
        test_r2 = r2_score(y_test, y_pred_test)
        n = len(y_test)
        p = X_test.shape[1]
        adj_r2 = 1 - (1 - test_r2) * (n - 1) / (n - p - 1) if n > p + 1 else test_r2

        results[name] = {
            "best_params": grid.best_params_,
            "cv_rmse": cv_rmse,
            "train_rmse": train_rmse,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "test_r2": test_r2,
            "adj_r2": adj_r2,
            "predictions": y_pred_test,
        }
        fitted_models[name] = (best_model, use_scaled)

        print(f"  Best params: {grid.best_params_}")
        print(f"  CV RMSE:     {cv_rmse:.3f}")
        print(f"  Train RMSE:  {train_rmse:.3f}")
        print(f"  Test RMSE:   {test_rmse:.3f}")
        print(f"  Test MAE:    {test_mae:.3f}")
        print(f"  Test R2:     {test_r2:.3f}")
        print(f"  Adj R2:      {adj_r2:.3f}")

    # --- Stacking ensemble ---
    print("\n--- StackingEnsemble ---")
    estimators = [
        ("ridge", Pipeline([("scaler", StandardScaler()), ("model", Ridge())])),
        ("lasso", Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))])),
        ("rf", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        ("gb", GradientBoostingRegressor(n_estimators=200, random_state=42)),
        ("xgb", XGBRegressor(n_estimators=200, random_state=42, verbosity=0)),
    ]
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=5, n_jobs=-1
    )
    stack.fit(X_train.values, y_train)
    y_pred_stack = stack.predict(X_test.values)
    stack_rmse = np.sqrt(mean_squared_error(y_test, y_pred_stack))
    stack_mae = mean_absolute_error(y_test, y_pred_stack)
    stack_r2 = r2_score(y_test, y_pred_stack)
    n = len(y_test)
    p = X_test.shape[1]
    stack_adj_r2 = 1 - (1 - stack_r2) * (n - 1) / (n - p - 1) if n > p + 1 else stack_r2

    results["StackingEnsemble"] = {
        "best_params": "N/A",
        "cv_rmse": "N/A",
        "train_rmse": np.sqrt(mean_squared_error(y_train, stack.predict(X_train.values))),
        "test_rmse": stack_rmse,
        "test_mae": stack_mae,
        "test_r2": stack_r2,
        "adj_r2": stack_adj_r2,
        "predictions": y_pred_stack,
    }
    fitted_models["StackingEnsemble"] = (stack, False)

    print(f"  Test RMSE:   {stack_rmse:.3f}")
    print(f"  Test MAE:    {stack_mae:.3f}")
    print(f"  Test R2:     {stack_r2:.3f}")
    print(f"  Adj R2:      {stack_adj_r2:.3f}")

    return results, fitted_models, scaler


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_model_comparison(results, target):
    """Bar chart comparing test RMSE across all models."""
    names = list(results.keys())
    rmses = [results[n]["test_rmse"] for n in names]
    r2s = [results[n]["test_r2"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # RMSE comparison
    colors = sns.color_palette("viridis", len(names))
    bars = axes[0].barh(names, rmses, color=colors)
    axes[0].set_xlabel("Test RMSE")
    axes[0].set_title(f"Model Comparison - RMSE ({target})")
    for bar, val in zip(bars, rmses):
        axes[0].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                     f"{val:.2f}", va="center", fontsize=9)

    # R2 comparison
    bars2 = axes[1].barh(names, r2s, color=colors)
    axes[1].set_xlabel("Test R-squared")
    axes[1].set_title(f"Model Comparison - R2 ({target})")
    for bar, val in zip(bars2, r2s):
        axes[1].text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                     f"{val:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150)
    plt.close()
    print(f"\nSaved: {OUTPUT_DIR}/model_comparison.png")


def plot_predictions(results, y_test, player_names, target):
    """Scatter plot of predicted vs actual for the best model."""
    # Find best model by test RMSE
    best_name = min(results, key=lambda k: results[k]["test_rmse"])
    y_pred = results[best_name]["predictions"]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(y_test, y_pred, alpha=0.6, edgecolors="black", linewidths=0.5, s=50)

    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect prediction")

    # Annotate outliers (top 10 by absolute error)
    if player_names is not None:
        errors = np.abs(y_test - y_pred)
        top_idx = np.argsort(errors)[-10:]
        for idx in top_idx:
            ax.annotate(
                player_names.iloc[idx],
                (y_test[idx], y_pred[idx]),
                fontsize=7, alpha=0.8,
                xytext=(5, 5), textcoords="offset points",
            )

    ax.set_xlabel(f"Actual {target}")
    ax.set_ylabel(f"Predicted {target}")
    ax.set_title(f"Best Model ({best_name}) - Predicted vs Actual {target}\n"
                 f"RMSE: {results[best_name]['test_rmse']:.2f}, "
                 f"R2: {results[best_name]['test_r2']:.3f}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "best_model_predictions.png"), dpi=150)
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/best_model_predictions.png")


def plot_feature_importance(fitted_models, feature_names, target):
    """Plot feature importances from tree-based models."""
    tree_models = ["RandomForest", "GradientBoosting", "XGBoost"]
    available = [m for m in tree_models if m in fitted_models]

    if not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(7 * len(available), 8))
    if len(available) == 1:
        axes = [axes]

    for ax, name in zip(axes, available):
        model, _ = fitted_models[name]
        importances = model.feature_importances_
        indices = np.argsort(importances)[-15:]  # top 15 features

        ax.barh(
            [feature_names[i] for i in indices],
            importances[indices],
            color=sns.color_palette("viridis", len(indices)),
        )
        ax.set_xlabel("Feature Importance")
        ax.set_title(f"{name} - Top 15 Features")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/feature_importance.png")


def plot_residuals(results, y_test, target):
    """Residual distribution plot for the best model."""
    best_name = min(results, key=lambda k: results[k]["test_rmse"])
    y_pred = results[best_name]["predictions"]
    residuals = y_test - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Residual scatter
    axes[0].scatter(y_pred, residuals, alpha=0.6, edgecolors="black", linewidths=0.5)
    axes[0].axhline(y=0, color="r", linestyle="--")
    axes[0].set_xlabel(f"Predicted {target}")
    axes[0].set_ylabel("Residual")
    axes[0].set_title(f"Residual Plot ({best_name})")

    # Residual histogram
    axes[1].hist(residuals, bins=30, edgecolor="black", alpha=0.7, color="steelblue")
    axes[1].axvline(x=0, color="r", linestyle="--")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title(f"Residual Distribution ({best_name})")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "residuals.png"), dpi=150)
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/residuals.png")


def plot_correlation_heatmap(X, target_name):
    """Plot a correlation heatmap of features."""
    corr = X.corr()
    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, annot=False,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()
    print(f"Saved: {OUTPUT_DIR}/correlation_heatmap.png")


def save_results_summary(results, target):
    """Save a CSV summary of all model results."""
    rows = []
    for name, metrics in results.items():
        rows.append({
            "Model": name,
            "CV_RMSE": metrics["cv_rmse"],
            "Train_RMSE": metrics["train_rmse"],
            "Test_RMSE": metrics["test_rmse"],
            "Test_MAE": metrics["test_mae"],
            "Test_R2": metrics["test_r2"],
            "Adj_R2": metrics["adj_r2"],
            "Best_Params": str(metrics["best_params"]),
        })
    df = pd.DataFrame(rows)
    df = df.sort_values("Test_RMSE")
    path = os.path.join(OUTPUT_DIR, "model_results.csv")
    df.to_csv(path, index=False)
    print(f"\nSaved: {path}")
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(df[["Model", "Test_RMSE", "Test_MAE", "Test_R2", "Adj_R2"]].to_string(index=False))
    print("=" * 70)

    best = df.iloc[0]
    print(f"\nBest model: {best['Model']} (Test RMSE: {best['Test_RMSE']:.3f}, R2: {best['Test_R2']:.3f})")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(train_start, train_end, test_start, test_end, target):
    """Execute the full prediction pipeline."""
    # Load data
    print("Loading training data...")
    train_data = load_data(train_start, train_end, target)
    print("Loading test data...")
    test_data = load_data(test_start, test_end, target)

    # Prepare features
    X_train, y_train, player_names_train = prepare_features(train_data, target)
    X_test, y_test, player_names_test = prepare_features(test_data, target)

    # Ensure columns match
    common_cols = X_train.columns.intersection(X_test.columns)
    X_train = X_train[common_cols]
    X_test = X_test[common_cols]

    print(f"\nRaw features: {len(common_cols)}")

    # Feature engineering
    X_train, X_test = engineer_features(X_train, X_test)
    print(f"Features after engineering: {X_train.shape[1]}")

    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Correlation heatmap
    plot_correlation_heatmap(X_train, target)

    # Train and evaluate all models
    results, fitted_models, scaler = train_and_evaluate(
        X_train, y_train, X_test, y_test, player_names_test, target
    )

    # Visualizations
    plot_model_comparison(results, target)
    plot_predictions(results, y_test, player_names_test, target)
    plot_feature_importance(fitted_models, X_train.columns.tolist(), target)
    plot_residuals(results, y_test, target)
    save_results_summary(results, target)


def main():
    parser = argparse.ArgumentParser(description="NBA Draft Prediction Model")
    parser.add_argument("--target", type=str, default="ADVANCED_WS",
                        help="Target variable (default: ADVANCED_WS)")
    parser.add_argument("--train_start", type=int, required=True,
                        help="Training data start year")
    parser.add_argument("--train_end", type=int, required=True,
                        help="Training data end year")
    parser.add_argument("--test_start", type=int, required=True,
                        help="Test data start year")
    parser.add_argument("--test_end", type=int, required=True,
                        help="Test data end year")
    args = parser.parse_args()

    run_pipeline(args.train_start, args.train_end, args.test_start, args.test_end, args.target)


if __name__ == "__main__":
    main()
