import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np


# CONFIG

CSV_FILES = [
    "data/Dataset2-A/Cell_Level_Summary_Data_A_0202_Anonymised.csv",
    "data/Dataset2-A/Cell_Level_Summary_Data_A_0204_Anonymised.csv",
    "data/Dataset2-A/Cell_Level_Summary_Data_A_0205_Anonymised.csv",
    "data/Dataset2-A/Cell_Level_Summary_Data_A_0206_Anonymised.csv",
    "data/Dataset2-A/Cell_Level_Summary_Data_A_0302_Anonymised.csv",
]

TIMESTAMP_COL = "datetime_i"
ENTITY_COL = "EUtranCellFDDId"
TARGET_COL = "rrc_users"

OUT_DIR = Path("outputs/prophet")
OUT_DIR.mkdir(parents=True, exist_ok=True)



# LOAD + COMBINE

def load_all_days(csv_files):
    dfs = []

    for file in csv_files:
        print(f"Loading {file}...")
        df = pd.read_csv(
            file,
            usecols=[TIMESTAMP_COL, ENTITY_COL, TARGET_COL],
            low_memory=False
        )
        df.columns = df.columns.str.strip()

        # keep only rows that actually contain a time
        raw_ts = df[TIMESTAMP_COL].astype(str).str.strip()
        df = df[raw_ts.str.contains(":")].copy()

        df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
        df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

        df = df.dropna(subset=[TIMESTAMP_COL, ENTITY_COL, TARGET_COL]).copy()

        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)
    all_df = all_df.sort_values([ENTITY_COL, TIMESTAMP_COL]).reset_index(drop=True)

    print("\nCombined data summary:")
    print("Rows:", len(all_df))
    print("Unique cells:", all_df[ENTITY_COL].nunique())
    print("Date range:", all_df[TIMESTAMP_COL].min(), "to", all_df[TIMESTAMP_COL].max())

    return all_df



# PREPARE ONE CELL FOR PROPHET
def prepare_prophet_data(df, cell_id):
    cell_df = df[df[ENTITY_COL] == cell_id][[TIMESTAMP_COL, TARGET_COL]].copy()
    cell_df = cell_df.rename(columns={TIMESTAMP_COL: "ds", TARGET_COL: "y"})
    cell_df = cell_df.sort_values("ds")

    # if duplicate timestamps exist for same cell, average them
    cell_df = cell_df.groupby("ds", as_index=False)["y"].mean()

    return cell_df



# FIT + FORECAST

def run_prophet_for_cell(df, cell_id, forecast_hours=12):
    prophet_df = prepare_prophet_data(df, cell_id)

    if len(prophet_df) < 24:
        print(f"Skipping {cell_id}: not enough observations ({len(prophet_df)})")
        return None

    print(f"Fitting Prophet for {cell_id} with {len(prophet_df)} observations...")

    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=False,
        yearly_seasonality=False
    )

    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=forecast_hours, freq="h")
    forecast = model.predict(future)

    # save forecast table
    forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].to_csv(
        OUT_DIR / f"{cell_id}_forecast.csv",
        index=False
    )

    # forecast plot
    fig1 = model.plot(forecast)
    plt.title(f"Prophet forecast for {cell_id} - {TARGET_COL}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{cell_id}_forecast.png", dpi=200)
    plt.close()

    # components plot
    fig2 = model.plot_components(forecast)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{cell_id}_components.png", dpi=200)
    plt.close()

    return forecast




# ============================================================
# MAIN
# ============================================================
def main():
    df = load_all_days(CSV_FILES)

    # choose a few cells with the most data
    top_cells = df[ENTITY_COL].value_counts().head(3).index.tolist()

    print("\nTop cells selected:")
    for c in top_cells:
        print(c)

    for cell_id in top_cells:
        run_prophet_for_cell(df, cell_id, forecast_hours=12)

    print("\nDone.")
    print(f"Outputs saved to: {OUT_DIR}")




    # prophet_df must have columns: ds, y
    prophet_df = prepare_prophet_data(df, cell_id)

    # split: train on everything except last 24 hours
    cutoff = prophet_df["ds"].max() - pd.Timedelta(hours=24)

    train_df = prophet_df[prophet_df["ds"] <= cutoff].copy()
    test_df  = prophet_df[prophet_df["ds"] > cutoff].copy()

    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=False,
        yearly_seasonality=False
    )
    model.fit(train_df)

    # make predictions only for the test timestamps
    future_test = test_df[["ds"]].copy()
    forecast_test = model.predict(future_test)

    # combine actual and predicted
    results = test_df.merge(
        forecast_test[["ds", "yhat", "yhat_lower", "yhat_upper"]],
        on="ds",
        how="left"
    )

    print(results.head(10))

    # accuracy
    mae = mean_absolute_error(results["y"], results["yhat"])
    rmse = np.sqrt(mean_squared_error(results["y"], results["yhat"]))

    print("MAE:", mae)
    print("RMSE:", rmse)

    # plot actual vs predicted
    plt.figure(figsize=(10, 5))
    plt.plot(results["ds"], results["y"], marker="o", label="Actual")
    plt.plot(results["ds"], results["yhat"], marker="o", label="Predicted")
    plt.fill_between(
        results["ds"],
        results["yhat_lower"],
        results["yhat_upper"],
        alpha=0.2
    )
    plt.xticks(rotation=45)
    plt.title(f"Test-set prediction for {cell_id}")
    plt.xlabel("Time")
    plt.ylabel("rrc_users")
    plt.legend()
    plt.tight_layout()
    plt.show()


    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=False,
        yearly_seasonality=False
    )
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=12, freq="h")
    forecast = model.predict(future)

    last_train_time = prophet_df["ds"].max()
    pred_12h = forecast[forecast["ds"] > last_train_time][
        ["ds", "yhat", "yhat_lower", "yhat_upper"]
    ]

    plt.figure(figsize=(10, 5))
    plt.plot(pred_12h["ds"], pred_12h["yhat"], marker="o", label="Predicted")
    plt.fill_between(
        pred_12h["ds"],
        pred_12h["yhat_lower"],
        pred_12h["yhat_upper"],
        alpha=0.2,
        label="Uncertainty"
    )
    plt.xticks(rotation=45)
    plt.xlabel("Time")
    plt.ylabel("Predicted rrc_users")
    plt.title("Next 12-hour forecast")
    plt.legend()
    plt.tight_layout()
    plt.show()
    
if __name__ == "__main__":
    main()