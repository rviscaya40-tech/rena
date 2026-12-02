# Fuel Inventory Dashboard

**Analysis of Fuel Inventory Patterns and Stock Levels in Gasoline Stations Using Data Mining**

An interactive Streamlit dashboard that uses classification (Random Forest) and clustering (K-Means) to study fuel stock levels and help station managers decide when and how much to order.

## The 6 required modules

| Module | Where to find it | What it contains |
| --- | --- | --- |
| 1. Data Exploration | Tab 1 | Dataset overview, first 20 records, summary statistics, sales trends, distributions (histogram), missing-value analysis |
| 2. Data Mining Analysis | Tab 2 | Random Forest (Accuracy, Precision, Recall, F1-Score, Confusion Matrix, important factors); K-Means (cluster table, Silhouette Score, Elbow Method) |
| 3. Interactive Visualization | Tab 3 | Dynamic charts, sidebar filters (Station, Fuel Type, Date Range, K), comparison of stations and fuels, drill-down into one station and fuel |
| 4. Interpretation and Insights | Tab 4 | Plain-language explanations of the patterns, cluster descriptions, and the model's predictions |
| 5. Decision Support | Tab 5 | Priority indicators (High / Medium / Low), actions, suggested reorder levels, recommended management actions, decisions supported |
| 6. Reporting | Tab 6 | Downloadable HTML report (open in a browser, print to PDF), priority table CSV, and data-with-results CSV |

The Random Forest uses today's record to predict the stock status of the **next** record (Low, Normal, or Overstock).

## Files

| File | What it does |
| --- | --- |
| `app.py` | The Streamlit dashboard (this is the main file) |
| `rules.py` | Business rules, data cleaning, insights, priority table, and report builder |
| `generate_data.py` | Makes fake sample data (the app also does this by itself) |
| `requirements.txt` | List of Python packages to install |
| `run_app.bat` | Windows one-click start (installs packages and runs the app) |
| `data/fuel_inventory.csv` | Sample (fake) data |
| `README.md` | This guide |

Keep `app.py`, `rules.py`, `generate_data.py`, and `requirements.txt` in the **same folder**. Name the main file exactly `app.py` (not `app (2).py`).

## Quick start (Windows)

Double-click `run_app.bat`. The first time needs internet to install the packages.

## How to run (step by step)

1. Install Python 3.9 or newer.
2. Open Command Prompt in the project folder.
3. Install the packages:

   ```
   python -m pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```
   python -m streamlit run app.py
   ```

## Put it online (GitHub to Streamlit Community Cloud)

1. Create a GitHub repository.
2. Upload ALL files to the **main folder** of the repository (including the `data` folder). `requirements.txt` must be there.
3. Go to https://share.streamlit.io and sign in with GitHub.
4. Click **Create app**, choose your repository and branch, set the main file path to `app.py`, and click **Deploy**.
5. If you change a file later, upload it to GitHub again. Then click Manage app > Reboot app.

## Use your own data

Upload a CSV file in the left panel. It must have these columns:

`Date, Station, FuelType, BeginningStock, Deliveries, Sales, EndingStock, ReorderLevel`

- Dates like `2026-01-31` or `31/01/2026` both work.
- Numbers like `12,000` work too. Stock and sales are in liters.
- Each Station and FuelType should have one row per day, so the next-day prediction works well.
- Rows with missing or invalid values are removed, and the Data Exploration tab shows how many.
- Hide or code real station names if the owners ask you to.

To use your data all the time, replace `data/fuel_inventory.csv` with your file (same name and columns).

## Change the rules

Open `rules.py`:

- **Low:** ending stock is below the reorder level.
- **Overstock:** ending stock is more than 3 times the reorder level (change `OVERSTOCK_MULTIPLIER`).
- **Normal:** everything else.
- **LEAD_TIME_DAYS:** days for a delivery to arrive (used for priorities and the suggested reorder level).

## Common problems

| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError: plotly` (or another package) | Run `python -m pip install -r requirements.txt`. On Streamlit Cloud, check that `requirements.txt` is in the main folder of the repository, then Manage app > Reboot app. |
| `The file 'rules.py' was not found` | Put `rules.py` in the same folder as `app.py`. |
| `Your file is missing these columns` | Rename your CSV columns to match the list in "Use your own data". |
| `streamlit` is not recognized | Use `python -m streamlit run app.py` instead. |
| Streamlit Cloud still uses an old `app (2).py` | Delete the old file on GitHub, then set the main file path to `app.py` in the app settings. |

## Note

The sample data is fake. Replace it with real, approved station records before your defense.
