"""
NBA Draft Model - Demo Script

Generates a synthetic dataset that mimics the structure of real college
basketball stats, then runs the full model pipeline to demonstrate
all algorithms, evaluation metrics, and visualizations.

Usage:
    python run_demo.py
"""

import os

import numpy as np
import pandas as pd


def generate_synthetic_data(n_players, start_year, end_year, seed=42):
    """Generate synthetic college basketball stats that mirror real data structure.

    The synthetic target (Win Shares) is a noisy function of the features,
    simulating the difficulty of predicting NBA success from college stats.
    """
    rng = np.random.RandomState(seed)

    first_names = [
        "James", "Michael", "Chris", "Anthony", "Kevin", "DeAndre", "Marcus",
        "Tyler", "Brandon", "Jaylen", "Zion", "Luka", "Trae", "Ja", "LaMelo",
        "Cade", "Jalen", "Paolo", "Victor", "Scoot", "Amen", "Ausar", "Chet",
        "Jabari", "Keegan", "Bennedict", "Jaden", "Dyson", "Shaedon", "Jeremy",
    ]
    last_names = [
        "Johnson", "Williams", "Brown", "Davis", "Miller", "Wilson", "Moore",
        "Taylor", "Anderson", "Thomas", "Jackson", "White", "Harris", "Martin",
        "Thompson", "Garcia", "Robinson", "Clark", "Lewis", "Walker", "Young",
        "Allen", "King", "Wright", "Scott", "Green", "Baker", "Hill", "Adams",
        "Nelson",
    ]
    colleges = [
        "Duke", "Kentucky", "Kansas", "North Carolina", "UCLA", "Gonzaga",
        "Michigan", "Arizona", "Villanova", "Baylor", "Auburn", "Tennessee",
        "Alabama", "Texas", "Ohio State", "Indiana", "Florida", "UConn",
        "Memphis", "LSU",
    ]
    positions = ["G", "F", "C", "G-F", "F-C"]
    years = list(range(start_year, end_year))

    data = {
        "year": rng.choice(years, n_players),
        "player_name": [
            f"{rng.choice(first_names)} {rng.choice(last_names)}" for _ in range(n_players)
        ],
        "college": rng.choice(colleges, n_players),
        "position": rng.choice(positions, n_players),
        "points": rng.uniform(200, 800, n_players),
        "assists": rng.uniform(30, 250, n_players),
        "rebounds": rng.uniform(50, 400, n_players),
        "steals": rng.uniform(10, 80, n_players),
        "blocks": rng.uniform(5, 100, n_players),
        "turnovers": rng.uniform(30, 150, n_players),
        "minutes_played": rng.uniform(400, 1200, n_players),
        "field_goals": rng.uniform(50, 300, n_players),
        "field_goal_attempts": rng.uniform(120, 600, n_players),
        "field_goal_percentage": rng.uniform(0.35, 0.65, n_players),
        "three_point_field_goals": rng.uniform(0, 100, n_players),
        "three_point_field_goal_attempts": rng.uniform(0, 250, n_players),
        "three_point_field_goal_percentage": rng.uniform(0.0, 0.45, n_players),
        "two_point_field_goals": rng.uniform(40, 250, n_players),
        "two_point_field_goal_attempts": rng.uniform(80, 400, n_players),
        "two_point_field_goal_percentage": rng.uniform(0.40, 0.70, n_players),
        "free_throws": rng.uniform(30, 200, n_players),
        "free_throw_percentage": rng.uniform(0.55, 0.90, n_players),
        "personal_fouls": rng.uniform(30, 120, n_players),
        "true_shooting_percentage": rng.uniform(0.45, 0.65, n_players),
        "effective_field_goal_percentage": rng.uniform(0.40, 0.60, n_players),
    }

    df = pd.DataFrame(data)

    # Generate a realistic target: Win Shares as a noisy function of stats
    ws = (
        0.05 * df["points"]
        + 0.03 * df["rebounds"]
        + 0.04 * df["assists"]
        + 0.02 * df["steals"]
        + 0.02 * df["blocks"]
        - 0.03 * df["turnovers"]
        + 30 * df["true_shooting_percentage"]
        + 20 * df["field_goal_percentage"]
        - 10
        + rng.normal(0, 15, n_players)  # noise
    )
    df["ADVANCED_WS"] = np.clip(ws, 0, 250)

    return df


def main():
    print("NBA Draft Prediction Model - Demo")
    print("=" * 50)
    print("Generating synthetic college basketball data...\n")

    # Generate train and test datasets
    train_data = generate_synthetic_data(800, 2000, 2016, seed=42)
    test_data = generate_synthetic_data(200, 2016, 2022, seed=99)

    # Save datasets in the expected format
    train_path = "merged_2000-2016_cleaned.csv"
    test_path = "merged_2016-2022_cleaned.csv"
    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)
    print(f"Saved training data: {train_path} ({len(train_data)} players)")
    print(f"Saved test data:     {test_path} ({len(test_data)} players)")

    # Run the model pipeline
    from nba_draft_model import run_pipeline

    run_pipeline(
        train_start=2000,
        train_end=2016,
        test_start=2016,
        test_end=2022,
        target="ADVANCED_WS",
    )

    print("\n" + "=" * 50)
    print("Demo complete! Check the 'results/' directory for outputs:")
    print("  - model_comparison.png    (RMSE & R2 bar charts)")
    print("  - best_model_predictions.png (predicted vs actual)")
    print("  - feature_importance.png  (top features per model)")
    print("  - residuals.png           (residual analysis)")
    print("  - correlation_heatmap.png (feature correlations)")
    print("  - model_results.csv       (full metrics table)")


if __name__ == "__main__":
    main()
