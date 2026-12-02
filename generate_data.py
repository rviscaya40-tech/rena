"""Make SAMPLE fuel inventory data for testing the dashboard.

You do NOT need to run this file. The dashboard makes the sample data by itself
when no CSV file is found.

Optional:  python generate_data.py
Output:    data/fuel_inventory.csv

This is fake data. Replace it with your real station records
(same column names) before your defense.
"""
import os

import numpy as np
import pandas as pd


def make_sample_data(seed=42, n_days=180):
    """Return a DataFrame of fake daily fuel inventory records."""
    rng = np.random.default_rng(seed)
    stations = ["Station A", "Station B", "Station C"]
    fuels = {"Diesel": 3500, "Unleaded": 3000, "Premium": 1500}  # average daily sales (liters)
    days = pd.date_range("2026-01-01", periods=n_days, freq="D")

    rows = []
    for station in stations:
        for fuel, avg_sales in fuels.items():
            stock = 12000
            reorder = avg_sales  # simple reorder level
            for day in days:
                weekend_boost = 1.2 if day.dayofweek >= 4 else 1.0
                sales = int(rng.normal(avg_sales * weekend_boost, avg_sales * 0.2))
                sales = max(sales, 200)
                deliveries = 0
                if stock - sales < reorder * 1.5 and rng.random() < 0.7:
                    deliveries = int(rng.choice([8000, 10000, 12000]))
                ending = max(stock + deliveries - sales, 0)
                rows.append({
                    "Date": day,
                    "Station": station,
                    "FuelType": fuel,
                    "BeginningStock": stock,
                    "Deliveries": deliveries,
                    "Sales": sales,
                    "EndingStock": ending,
                    "ReorderLevel": reorder,
                })
                stock = ending
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = make_sample_data()
    os.makedirs("data", exist_ok=True)
    data.to_csv("data/fuel_inventory.csv", index=False)
    print(f"Saved {len(data)} records to data/fuel_inventory.csv")
