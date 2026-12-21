import argparse
import json
from pathlib import Path
from sonora.data import generate_demo_data, load_data
from sonora.features import make_features, chronological_split
from sonora.model import build_model, predict_anomalies
from sonora.evaluation import classification_metrics, rule_baseline
from sonora.visualize import save_plots


def run(data_path="data/demo_climate.csv", output_dir="outputs", seed=42) -> dict:
    data_path, output_dir = Path(data_path), Path(output_dir)
    if not data_path.exists():
        print(f"No dataset found at {data_path}; generating synthetic demo data.")
        generate_demo_data(data_path, seed=seed)
    df = load_data(data_path)
    features = make_features(df)
    labels = df["is_injected_anomaly"].astype(int)
    X_train, X_test, y_train, y_test = chronological_split(features, labels)

    model = build_model(random_state=seed)
    model.fit(X_train)
    model_predictions = predict_anomalies(model, X_test)

    split_index = len(X_train)
    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:].reset_index(drop=True)
    baseline_predictions = rule_baseline(train_df, test_df)

    results = {
        "project": "PROJECT SONORA",
        "data_type": "synthetic demonstration data" if "demo_climate" in data_path.name else "user-provided data",
        "total_observations": int(len(df)),
        "train_observations": int(len(X_train)),
        "test_observations": int(len(X_test)),
        "model": classification_metrics(y_test, model_predictions),
        "rule_baseline": classification_metrics(y_test, baseline_predictions),
        "caution": "Synthetic demo results do not establish performance on real weather observations."
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = test_df[["date", "temperature_c", "precipitation_mm", "is_injected_anomaly"]].copy()
    predictions["model_prediction"] = model_predictions
    predictions["baseline_prediction"] = baseline_predictions
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    save_plots(test_df, model_predictions, output_dir)
    print(json.dumps(results, indent=2))
    print(f"Saved results to {output_dir.resolve()}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Run PROJECT SONORA anomaly detection.")
    parser.add_argument("--data", default="data/demo_climate.csv")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.data, args.output, args.seed)


if __name__ == "__main__":
    main()
