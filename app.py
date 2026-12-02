import os

import streamlit as st

st.set_page_config(page_title="Fuel Inventory Dashboard", layout="wide")

# ---------- 0. CHECK PACKAGES AND FILES ----------
# Show a clear message (instead of a confusing crash) if something is missing.
try:
    import numpy  # noqa: F401
    import pandas as pd
    import plotly.express as px
    import sklearn  # noqa: F401
    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score, silhouette_score)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    from generate_data import make_sample_data
    from rules import (CLUSTER_FEATURES, LEAD_TIME_DAYS, MODEL_FEATURES, NUMERIC_COLUMNS,
                       REQUIRED_COLUMNS, build_report_html, check_columns, describe_clusters,
                       make_insights, make_recommendations, missing_report, prepare_data,
                       priority_table)
except ModuleNotFoundError as e:
    if e.name in ("rules", "generate_data"):
        st.error(
            f"The file '{e.name}.py' was not found.\n\n"
            "Fix: put app.py, rules.py, generate_data.py, and requirements.txt "
            "in the same folder (the main folder of your GitHub repository)."
        )
    else:
        st.error(
            f"The package '{e.name}' is not installed.\n\n"
            "Fix: run  python -m pip install -r requirements.txt\n\n"
            "On Streamlit Cloud: make sure requirements.txt is in your GitHub repository, "
            "then click Manage app > Reboot app."
        )
    st.stop()

st.title("FUEL INVENTORY DASHBOARD")
st.caption("Analysis of Fuel Inventory Patterns and Stock Levels in Gasoline Stations Using Data Mining")

DEFAULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fuel_inventory.csv")
VALUE_COLUMNS = ["BeginningStock", "Deliveries", "Sales", "EndingStock"]


@st.cache_data
def load_sample():
    """Use data/fuel_inventory.csv if it exists. If not, make sample data."""
    if os.path.exists(DEFAULT_FILE):
        try:
            return pd.read_csv(DEFAULT_FILE)
        except Exception:
            pass
    return make_sample_data()


# ---------- 1. LOAD DATA ----------
uploaded = st.sidebar.file_uploader("Upload your CSV file", type="csv")
if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded)
    except Exception:
        st.error("The CSV file could not be read. Please check the file and try again.")
        st.stop()
else:
    raw = load_sample()
    st.sidebar.info("Showing sample (fake) data. Upload your CSV to use real data.")

missing = check_columns(raw)
if missing:
    st.error(
        f"Your file is missing these columns: {', '.join(missing)}\n\n"
        "Needed columns: Date, Station, FuelType, BeginningStock, Deliveries, Sales, EndingStock, ReorderLevel"
    )
    st.stop()

df = prepare_data(raw)
if df.empty:
    st.error("No valid rows were found. Check that Date and the stock columns have correct values.")
    st.stop()

# ---------- 2. FILTERS ----------
st.sidebar.header("Filters")
station_options = sorted(df["Station"].unique())
fuel_options = sorted(df["FuelType"].unique())
stations = st.sidebar.multiselect("Station", station_options, station_options)
fuels = st.sidebar.multiselect("Fuel Type", fuel_options, fuel_options)
date_range = st.sidebar.date_input("Date Range", (df["Date"].min().date(), df["Date"].max().date()))
k = st.sidebar.slider("Number of clusters (K)", 2, 6, 3)

data = df[df["Station"].isin(stations) & df["FuelType"].isin(fuels)].copy()
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    data = data[(data["Date"] >= start) & (data["Date"] <= end)]

if data.empty:
    st.warning("No data for the selected filters. Please change the filters.")
    st.stop()

# ---------- 3. SUMMARY CARDS ----------
c1, c2, c3 = st.columns(3)
c1.metric("Total Records", f"{len(data):,}")
c2.metric("Low-Stock Records", f"{int((data['StockStatus'] == 'Low').sum()):,}")
c3.metric("Average Ending Stock (L)", f"{data['EndingStock'].mean():,.0f}")

# ---------- 4. CLUSTERING (K-Means) ----------
scaled = None
labels = None
if len(data) >= max(k, 7):
    scaled = StandardScaler().fit_transform(data[CLUSTER_FEATURES])
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(scaled)
    data["Cluster"] = ["Cluster " + str(x) for x in labels]
else:
    data["Cluster"] = "Cluster 0"
    st.warning("Not enough records to make clusters. Please widen the filters.")

profile = data.groupby("Cluster")[CLUSTER_FEATURES].mean().round(0).reset_index()
profile.insert(1, "Records", data.groupby("Cluster").size().values)

# ---------- 5. CLASSIFICATION (Random Forest) ----------
# The model uses today's record to predict the stock status of the NEXT record.
train = data.dropna(subset=["NextStatus"])
model = None
metrics = None
cm = None
importance = None
predicted_map = {}
latest = None
if train["NextStatus"].nunique() > 1 and len(train) >= 30:
    X_train, X_test, y_train, y_test = train_test_split(
        train[MODEL_FEATURES], train["NextStatus"], test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),
        "F1-Score": f1_score(y_test, pred, average="weighted", zero_division=0),
    }
    cm_labels = sorted(set(y_test) | set(pred))
    cm = pd.DataFrame(confusion_matrix(y_test, pred, labels=cm_labels), index=cm_labels, columns=cm_labels)
    importance = pd.DataFrame({"Factor": MODEL_FEATURES, "Importance": model.feature_importances_})
    importance = importance.sort_values("Importance", ascending=False).reset_index(drop=True)

    latest = data.sort_values("Date").groupby(["Station", "FuelType"]).tail(1).copy()
    latest["PredictedNextStatus"] = model.predict(latest[MODEL_FEATURES])
    predicted_map = {(r.Station, r.FuelType): r.PredictedNextStatus for r in latest.itertuples()}

# ---------- 6. INSIGHTS, PRIORITIES, REPORT ----------
insights = make_insights(
    data,
    accuracy=metrics["Accuracy"] if metrics else None,
    top_factor=importance.iloc[0]["Factor"] if importance is not None else None,
    top_share=importance.iloc[0]["Importance"] * 100 if importance is not None else None,
)
cluster_lines = describe_clusters(data)
priority = priority_table(data, predicted_map)
recommendations = make_recommendations(data)

summary_lines = [
    f"Records analyzed: {len(data):,}",
    f"Stations: {', '.join(sorted(data['Station'].unique()))}",
    f"Fuel types: {', '.join(sorted(data['FuelType'].unique()))}",
    f"Date coverage: {data['Date'].min():%Y-%m-%d} to {data['Date'].max():%Y-%m-%d}",
]
report_html = build_report_html(
    "Fuel Inventory Analysis Report", summary_lines, insights, cluster_lines, metrics, priority, recommendations
)

# ---------- 7. THE 6 MODULES ----------
tabs = st.tabs([
    "1. Data Exploration",
    "2. Data Mining Analysis",
    "3. Interactive Visualization",
    "4. Interpretation and Insights",
    "5. Decision Support",
    "6. Reporting",
])
tab1, tab2, tab3, tab4, tab5, tab6 = tabs

# ----- Module 1: Data Exploration -----
with tab1:
    st.subheader("Dataset overview")
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Records", f"{len(data):,}")
    o2.metric("Stations", data["Station"].nunique())
    o3.metric("Fuel types", data["FuelType"].nunique())
    o4.metric("Date coverage", f"{data['Date'].min():%Y-%m-%d} to {data['Date'].max():%Y-%m-%d}")
    st.write("First 20 records")
    st.dataframe(data[REQUIRED_COLUMNS + ["StockStatus"]].head(20))

    st.subheader("Summary statistics")
    st.dataframe(data[NUMERIC_COLUMNS].describe().round(1).T)

    st.subheader("Trends")
    sales_trend = data.groupby(["Date", "FuelType"])["Sales"].sum().reset_index()
    st.write("Total sales over time (liters)")
    st.plotly_chart(px.line(sales_trend, x="Date", y="Sales", color="FuelType"))

    st.subheader("Distributions")
    dist_col = st.selectbox("Choose a column", VALUE_COLUMNS)
    st.plotly_chart(px.histogram(data, x=dist_col, color="FuelType", nbins=30, barmode="overlay"))

    st.subheader("Missing-value analysis")
    st.write("Checked on the uploaded or sample file before cleaning.")
    st.dataframe(missing_report(raw))
    removed = len(raw) - len(df)
    if removed > 0:
        st.warning(f"{removed:,} rows were removed during cleaning because of missing or invalid values.")
    else:
        st.success("No rows were removed. All required values are present.")

# ----- Module 2: Data Mining Analysis -----
with tab2:
    st.subheader("Classification: Random Forest (predicts the next stock status)")
    if model is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
        m2.metric("Precision", f"{metrics['Precision']:.2%}")
        m3.metric("Recall", f"{metrics['Recall']:.2%}")
        m4.metric("F1-Score", f"{metrics['F1-Score']:.2%}")
        st.write("Confusion Matrix (rows = actual, columns = predicted)")
        st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues"))
        st.write("Which factors matter most?")
        st.plotly_chart(px.bar(importance, x="Factor", y="Importance"))
    else:
        st.info("Not enough variety or records to train the model. Try different filters.")

    st.subheader("Clustering: K-Means")
    st.dataframe(profile)
    if scaled is not None:
        sil = silhouette_score(scaled, labels, sample_size=min(2000, len(data)), random_state=42)
        st.metric("Silhouette Score (higher is better, max 1)", f"{sil:.2f}")
        ks = list(range(2, 7))
        inertias = [KMeans(n_clusters=i, n_init=10, random_state=42).fit(scaled).inertia_ for i in ks]
        st.write("Elbow Method (look for the bend to choose K)")
        st.plotly_chart(px.line(pd.DataFrame({"K": ks, "Inertia": inertias}), x="K", y="Inertia", markers=True))

# ----- Module 3: Interactive Visualization -----
with tab3:
    st.caption("Use the filters on the left. Hover, zoom, and click the legend of any chart to explore.")
    left, mid, right = st.columns(3)
    with left:
        st.subheader("Stock Status")
        st.plotly_chart(px.pie(data, names="StockStatus"))
    with mid:
        st.subheader("Sales vs. Ending Stock")
        st.plotly_chart(px.scatter(data, x="Sales", y="EndingStock", color="StockStatus"))
    with right:
        st.subheader("Cluster Profiles")
        st.plotly_chart(px.bar(profile, x="Cluster", y=CLUSTER_FEATURES, barmode="group"))

    st.subheader("Ending stock over time")
    trend = data.groupby(["Date", "FuelType"])["EndingStock"].sum().reset_index()
    st.plotly_chart(px.line(trend, x="Date", y="EndingStock", color="FuelType"))

    st.subheader("Comparison of stations and fuel types")
    measure = st.selectbox("Compare the average of", VALUE_COLUMNS, index=2)
    comp = data.groupby(["Station", "FuelType"])[measure].mean().round(0).reset_index()
    st.plotly_chart(px.bar(comp, x="Station", y=measure, color="FuelType", barmode="group"))
    low_share = (
        data.assign(LowStockPercent=(data["StockStatus"] == "Low") * 100)
        .groupby(["Station", "FuelType"])["LowStockPercent"].mean().round(1).reset_index()
    )
    st.write("Percent of records with Low stock")
    st.plotly_chart(px.bar(low_share, x="Station", y="LowStockPercent", color="FuelType", barmode="group"))

    st.subheader("Drill-down: one station and one fuel type")
    pick_station = st.selectbox("Station", sorted(data["Station"].unique()))
    fuel_choices = sorted(data[data["Station"] == pick_station]["FuelType"].unique())
    pick_fuel = st.selectbox("Fuel type", fuel_choices)
    detail = data[(data["Station"] == pick_station) & (data["FuelType"] == pick_fuel)].sort_values("Date")
    st.plotly_chart(px.line(detail, x="Date", y=["EndingStock", "ReorderLevel"]))
    st.write("Days with Low stock")
    st.dataframe(detail[detail["StockStatus"] == "Low"][["Date"] + NUMERIC_COLUMNS])

# ----- Module 4: Interpretation and Insights -----
with tab4:
    st.subheader("What the data shows")
    st.markdown("\n".join("- " + line for line in insights))

    st.subheader("Groups with similar fuel movement (clusters)")
    st.markdown("\n".join("- " + line for line in cluster_lines))

    st.subheader("What the model predicts")
    if model is not None:
        st.write(
            f"The model uses today's record to predict the next stock status. "
            f"It was correct about {metrics['Accuracy'] * 100:.0f}% of the time on test data."
        )
        st.dataframe(latest[["Station", "FuelType", "Date", "EndingStock", "ReorderLevel", "PredictedNextStatus"]])
    else:
        st.info("Not enough data to train the prediction model with the selected filters.")

# ----- Module 5: Decision Support -----
with tab5:
    st.subheader("Priority indicators")
    st.dataframe(priority)
    st.caption(
        "Days of stock left = latest ending stock divided by average daily sales. "
        f"Suggested reorder level = average daily sales x {LEAD_TIME_DAYS} days (delivery time) "
        "+ one standard deviation of sales (safety stock)."
    )
    for row in priority[priority["Priority"] == "High"].itertuples():
        st.error(f"HIGH PRIORITY - {row.Station}, {row.FuelType}: {row.Action}")

    st.subheader("Recommended management actions")
    for level, message in recommendations:
        getattr(st, level)(message)

    st.subheader("Decisions this analysis supports")
    st.markdown(
        "- **When to order:** order when the priority is High or the predicted next status is Low.\n"
        "- **How much to order:** use the suggested reorder level and reduce orders for overstocked fuel.\n"
        "- **Which station or fuel to watch first:** follow the priority table from top to bottom.\n"
        "- **Staff planning:** prepare more stock before the busiest day shown in the insights."
    )

# ----- Module 6: Reporting -----
with tab6:
    st.subheader("Download reports")
    st.write("The report has the data summary, key findings, model results, priorities, and recommendations.")
    st.download_button("Download full report (HTML, open in browser or print to PDF)",
                       report_html, "fuel_inventory_report.html", "text/html")
    st.download_button("Download priority table (CSV)", priority.to_csv(index=False),
                       "priority_table.csv", "text/csv")
    st.download_button("Download data with results (CSV)", data.to_csv(index=False),
                       "fuel_data_with_results.csv", "text/csv")
    with st.expander("Preview of key findings"):
        st.markdown("\n".join("- " + line for line in insights))
