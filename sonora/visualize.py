from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_plots(test_df: pd.DataFrame, predictions, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.to_datetime(test_df["date"])
    actual = test_df["is_injected_anomaly"].to_numpy() == 1
    predicted = predictions == 1

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(dates, test_df["temperature_c"], marker=".", linewidth=1)
    axes[0].scatter(dates[actual], test_df.loc[actual, "temperature_c"], marker="x", s=55, label="Injected anomaly")
    axes[0].scatter(dates[predicted], test_df.loc[predicted, "temperature_c"], facecolors="none", edgecolors="black", s=65, label="Model flagged")
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].legend()
    axes[1].bar(dates, test_df["precipitation_mm"], width=20)
    axes[1].set_ylabel("Precipitation (mm)")
    axes[1].set_xlabel("Month")
    fig.suptitle("PROJECT SONORA — held-out synthetic demonstration period")
    fig.tight_layout()
    fig.savefig(output_dir / "anomaly_timeline.png", dpi=160)
    plt.close(fig)

    counts = pd.crosstab(
        pd.Series(test_df["is_injected_anomaly"].to_numpy(), name="Actual"),
        pd.Series(predictions, name="Predicted")
    ).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    image = ax.imshow(counts.to_numpy(), interpolation="nearest")
    ax.set_xticks([0, 1], ["Normal", "Anomaly"])
    ax.set_yticks([0, 1], ["Normal", "Anomaly"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Model confusion matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(counts.iloc[i, j]), ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Count")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)
