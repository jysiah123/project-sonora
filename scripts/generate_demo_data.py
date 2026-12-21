from sonora.data import generate_demo_data

if __name__ == "__main__":
    df = generate_demo_data("data/demo_climate.csv", seed=42)
    print(f"Generated {len(df)} synthetic monthly observations.")
    print("Reminder: this is synthetic demonstration data, not measured weather.")
