"""Business rules and analysis helpers for the Fuel Inventory Dashboard.

Change the numbers here to match your gasoline stations.
"""
import html
import warnings

import numpy as np
import pandas as pd

# Overstock means ending stock is more than this many times the reorder level.
OVERSTOCK_MULTIPLIER = 3

# Days it takes for a fuel delivery to arrive (used for the suggested reorder level).
LEAD_TIME_DAYS = 2

NUMERIC_COLUMNS = ["BeginningStock", "Deliveries", "Sales", "EndingStock", "ReorderLevel"]
REQUIRED_COLUMNS = ["Date", "Station", "FuelType"] + NUMERIC_COLUMNS

# Columns used for clustering (K-Means).
CLUSTER_FEATURES = ["BeginningStock", "Deliveries", "Sales", "EndingStock"]

# Columns used by the classification model to predict the NEXT record's stock status.
MODEL_FEATURES = ["BeginningStock", "Deliveries", "Sales", "EndingStock", "DayOfWeek"]

FACTOR_NAMES = {
    "BeginningStock": "the beginning stock",
    "Deliveries": "the deliveries",
    "Sales": "the daily sales",
    "EndingStock": "the ending stock",
    "DayOfWeek": "the day of the week",
}

PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


# ---------------------------------------------------------------- cleaning
def check_columns(df):
    """Return a list of missing column names (empty list means all good)."""
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def parse_dates(series):
    """Turn text into dates. Try day-first dates (31/01/2026) if most values fail."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(series, errors="coerce")
        if len(series) and parsed.isna().mean() > 0.5:
            alt = pd.to_datetime(series, errors="coerce", dayfirst=True)
            if alt.isna().sum() < parsed.isna().sum():
                parsed = alt
    return parsed


def to_number(series):
    """Turn text like '12,000' into numbers. Bad values become NaN."""
    if not pd.api.types.is_numeric_dtype(series):
        series = series.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(series, errors="coerce")


def missing_report(raw):
    """Count missing or invalid values in each required column of the raw file."""
    total = len(raw)
    rows = []
    for col in REQUIRED_COLUMNS:
        if col == "Date":
            bad = int(parse_dates(raw[col]).isna().sum())
        elif col in NUMERIC_COLUMNS:
            bad = int(to_number(raw[col]).isna().sum())
        else:
            bad = int(raw[col].isna().sum())
        rows.append({
            "Column": col,
            "Missing or invalid": bad,
            "Percent": round(100.0 * bad / total, 2) if total else 0.0,
        })
    return pd.DataFrame(rows)


def prepare_data(raw):
    """Clean the data and add StockStatus, DayOfWeek, and NextStatus columns."""
    df = raw.copy()
    df["Date"] = parse_dates(df["Date"])
    for col in NUMERIC_COLUMNS:
        df[col] = to_number(df[col])
    df = df.dropna(subset=["Date"] + NUMERIC_COLUMNS)
    df["Station"] = df["Station"].astype(str)
    df["FuelType"] = df["FuelType"].astype(str)
    df = df.sort_values(["Station", "FuelType", "Date"]).reset_index(drop=True)

    # Low: below reorder level. Overstock: above reorder level x multiplier. Normal: the rest.
    df["StockStatus"] = np.select(
        [
            df["EndingStock"] < df["ReorderLevel"],
            df["EndingStock"] > df["ReorderLevel"] * OVERSTOCK_MULTIPLIER,
        ],
        ["Low", "Overstock"],
        default="Normal",
    )
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    # Stock status of the next record of the same station and fuel (what the model predicts).
    df["NextStatus"] = df.groupby(["Station", "FuelType"])["StockStatus"].shift(-1)
    return df


# ---------------------------------------------------------------- insights
def _pct(part, total):
    return 100.0 * part / total if total else 0.0


def _level(value, reference):
    if not reference:
        return "average"
    ratio = value / reference
    if ratio > 1.15:
        return "high"
    if ratio < 0.85:
        return "low"
    return "average"


def make_insights(data, accuracy=None, top_factor=None, top_share=None):
    """Explain the discovered patterns in simple language. Returns a list of sentences."""
    out = []
    total = len(data)
    if total == 0:
        return out

    is_low = (data["StockStatus"] == "Low").astype(float) * 100
    flag = data.assign(IsLow=is_low)
    low_n = int((data["StockStatus"] == "Low").sum())
    over_n = int((data["StockStatus"] == "Overstock").sum())
    out.append(
        f"Out of {total:,} records, {_pct(low_n, total):.1f}% are Low stock "
        f"and {_pct(over_n, total):.1f}% are Overstock."
    )

    by_fuel = flag.groupby("FuelType")["IsLow"].mean().sort_values(ascending=False)
    if by_fuel.iloc[0] > 0:
        out.append(f"{by_fuel.index[0]} is the fuel most at risk of low stock ({by_fuel.iloc[0]:.1f}% of its records).")

    if data["Station"].nunique() > 1:
        by_station = flag.groupby("Station")["IsLow"].mean().sort_values(ascending=False)
        if by_station.iloc[0] > 0:
            out.append(f"{by_station.index[0]} has the most low-stock records ({by_station.iloc[0]:.1f}% of its records).")

    sales_by_day = data.groupby(data["Date"].dt.day_name())["Sales"].mean()
    out.append(f"{sales_by_day.idxmax()} is the busiest day, with about {sales_by_day.max():,.0f} liters sold per record.")

    weekend = data[data["DayOfWeek"] >= 5]["Sales"]
    weekday = data[data["DayOfWeek"] < 5]["Sales"]
    if len(weekend) and len(weekday) and weekday.mean() > 0:
        diff = (weekend.mean() / weekday.mean() - 1) * 100
        word = "higher" if diff >= 0 else "lower"
        out.append(f"Weekend sales are {abs(diff):.1f}% {word} than weekday sales.")

    got = flag[flag["Deliveries"] > 0]["IsLow"]
    none = flag[flag["Deliveries"] <= 0]["IsLow"]
    if len(got) and len(none):
        out.append(
            f"Low stock happens in {none.mean():.1f}% of records with no delivery, "
            f"compared with {got.mean():.1f}% of records on delivery days."
        )

    if accuracy is not None:
        out.append(
            f"The Random Forest model predicts the next stock status correctly about {accuracy * 100:.0f}% of the time."
        )
    if top_factor is not None and top_share is not None:
        name = FACTOR_NAMES.get(top_factor, top_factor)
        out.append(f"The most important factor for predicting the next stock status is {name} ({top_share:.0f}% importance).")
    return out


def describe_clusters(data):
    """Describe each K-Means cluster in plain words. Returns a list of sentences."""
    lines = []
    if data.empty or "Cluster" not in data.columns:
        return lines
    overall_sales = data["Sales"].mean()
    overall_end = data["EndingStock"].mean()
    worst_name, worst_rate = None, 0.0
    for name, group in data.groupby("Cluster"):
        n = len(group)
        low_rate = _pct(int((group["StockStatus"] == "Low").sum()), n)
        sales_level = _level(group["Sales"].mean(), overall_sales)
        end_level = _level(group["EndingStock"].mean(), overall_end)
        lines.append(
            f"{name} ({n:,} records): {sales_level} sales and {end_level} ending stock. "
            f"{low_rate:.1f}% of its records are Low stock."
        )
        if low_rate > worst_rate:
            worst_name, worst_rate = name, low_rate
    if worst_name is not None:
        lines.append(f"{worst_name} is the most vulnerable group, because it has the highest share of Low stock records.")
    return lines


# ---------------------------------------------------------------- decision support
def make_recommendations(df):
    """Return a list of (level, message) tuples for general recommendations."""
    tips = []
    if df.empty:
        return tips

    low = df[df["StockStatus"] == "Low"]
    over = df[df["StockStatus"] == "Overstock"]

    if low.empty:
        tips.append(("success", "No low-stock records for the selected filters."))
    else:
        by_fuel = low.groupby("FuelType").size().sort_values(ascending=False)
        tips.append((
            "error",
            f"{by_fuel.index[0]} has the most low-stock records ({by_fuel.iloc[0]}). "
            "Order earlier or raise its reorder level.",
        ))

    if not over.empty:
        by_fuel = over.groupby("FuelType").size().sort_values(ascending=False)
        tips.append((
            "warning",
            f"{by_fuel.index[0]} is often overstocked ({by_fuel.iloc[0]} records). "
            "Order smaller amounts to save money and storage space.",
        ))

    busy_day = df.groupby(df["Date"].dt.day_name())["Sales"].mean().idxmax()
    tips.append(("info", f"{busy_day} has the highest average sales. Make sure stock is full before this day."))
    return tips


def priority_table(data, predicted=None):
    """Priority indicators and actions for each station and fuel type.

    predicted: optional dict {(station, fuel): "Low" / "Normal" / "Overstock"} from the model.
    """
    columns = [
        "Priority", "Station", "FuelType", "LatestEndingStock", "DaysOfStockLeft",
        "LowStockRate", "PredictedNextStatus", "ReorderLevel", "SuggestedReorderLevel", "Action",
    ]
    predicted = predicted or {}
    rows = []
    for (station, fuel), group in data.groupby(["Station", "FuelType"]):
        group = group.sort_values("Date")
        last = group.iloc[-1]
        avg_sales = group["Sales"].mean()
        std_sales = group["Sales"].std(ddof=0)
        low_rate = _pct(int((group["StockStatus"] == "Low").sum()), len(group))
        days_left = last["EndingStock"] / avg_sales if avg_sales > 0 else float("inf")
        pred = predicted.get((station, fuel), "n/a")
        suggested = int(round(avg_sales * LEAD_TIME_DAYS + std_sales))

        if pred == "Low" or last["EndingStock"] < last["ReorderLevel"] or days_left < LEAD_TIME_DAYS:
            priority = "High"
            action = "Order now. Schedule a delivery within 1 to 2 days."
        elif low_rate >= 10 or days_left < LEAD_TIME_DAYS + 2:
            priority = "Medium"
            action = "Plan a delivery this week and check the stock every day."
        elif last["StockStatus"] == "Overstock":
            priority = "Low"
            action = "No order needed. Reduce the size of the next order."
        else:
            priority = "Low"
            action = "Keep the current ordering schedule."

        rows.append({
            "Priority": priority,
            "Station": station,
            "FuelType": fuel,
            "LatestEndingStock": int(round(last["EndingStock"])),
            "DaysOfStockLeft": round(days_left, 1) if np.isfinite(days_left) else None,
            "LowStockRate": round(low_rate, 1),
            "PredictedNextStatus": pred,
            "ReorderLevel": int(round(last["ReorderLevel"])),
            "SuggestedReorderLevel": suggested,
            "Action": action,
        })
    table = pd.DataFrame(rows, columns=columns)
    if table.empty:
        return table
    table["_order"] = table["Priority"].map(PRIORITY_ORDER)
    table = table.sort_values(["_order", "LowStockRate"], ascending=[True, False]).drop(columns="_order")
    return table.reset_index(drop=True)


# ---------------------------------------------------------------- reporting
def build_report_html(title, summary_lines, insights, cluster_lines, metrics, priority, recommendations):
    """Build a simple HTML report. Open it in a browser and use Print > Save as PDF if needed."""
    e = html.escape

    def bullets(items):
        return "<ul>" + "".join(f"<li>{e(str(i))}</li>" for i in items) + "</ul>" if items else "<p>None.</p>"

    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>{e(title)}</title>",
        "<style>body{font-family:Arial,sans-serif;max-width:900px;margin:30px auto;padding:0 16px;color:#222}"
        "h1{font-size:22px}h2{font-size:17px;margin-top:26px;border-bottom:1px solid #ccc;padding-bottom:4px}"
        "table{border-collapse:collapse;width:100%;font-size:13px}"
        "th,td{border:1px solid #ccc;padding:5px 7px;text-align:left}th{background:#f0f0f0}</style>",
        "</head><body>",
        f"<h1>{e(title)}</h1>",
        f"<p>Report date: {pd.Timestamp.now().strftime('%Y-%m-%d')}</p>",
        "<h2>1. Summary of the data</h2>",
        bullets(summary_lines),
        "<h2>2. Key findings</h2>",
        bullets(insights),
        "<h2>3. Data mining results</h2>",
    ]
    if metrics:
        parts.append(
            "<p>Random Forest (predicts the next stock status): "
            + ", ".join(f"{e(k)} {v * 100:.1f}%" for k, v in metrics.items())
            + ".</p>"
        )
    else:
        parts.append("<p>The classification model could not be trained with the selected data.</p>")
    parts.append("<p>K-Means clustering groups:</p>")
    parts.append(bullets(cluster_lines))
    parts.append("<h2>4. Decisions and priority indicators</h2>")
    high = priority[priority["Priority"] == "High"] if not priority.empty else priority
    if len(high):
        parts.append("<p>Immediate actions:</p>")
        parts.append(bullets([f"{r.Station} - {r.FuelType}: {r.Action}" for r in high.itertuples()]))
    else:
        parts.append("<p>No station and fuel combination needs immediate action.</p>")
    parts.append(priority.to_html(index=False, border=0) if not priority.empty else "")
    parts.append("<h2>5. General recommendations</h2>")
    parts.append(bullets([msg for _, msg in recommendations]))
    parts.append("</body></html>")
    return "".join(parts)
