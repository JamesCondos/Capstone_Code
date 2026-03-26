import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest


# CONFIG
INPUT_CSV = "Cell_Level_Summary_Data_A_0202_Anonymised.csv"
TIMESTAMP_COL = "datetime_i"
ENTITY_COL = "EUtranCellFDDId"
METRIC = "rrc_users"
N_CLUSTERS = 4
ANOMALY_CONTAMINATION = 0.03
OUT_DIR = "outputs"



def load_and_prepare_data(csv_file: str) -> pd.DataFrame:
    use_cols = [TIMESTAMP_COL, ENTITY_COL, METRIC]
    df = pd.read_csv(csv_file, usecols=use_cols, low_memory=False)
    df.columns = df.columns.str.strip()

    raw_ts = df[TIMESTAMP_COL].astype(str).str.strip()

    # keep only rows that actually contain a time component
    has_time = raw_ts.str.contains(":")
    df = df[has_time].copy()

    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    df = df.dropna(subset=[TIMESTAMP_COL, ENTITY_COL]).copy()

    df[METRIC] = pd.to_numeric(df[METRIC], errors="coerce")
    df = df.dropna(subset=[METRIC]).copy()

    df["hour"] = df[TIMESTAMP_COL].dt.hour
    df = df.sort_values([ENTITY_COL, TIMESTAMP_COL]).reset_index(drop=True)

    print("Rows:", len(df))
    print("Unique entities:", df[ENTITY_COL].nunique())
    print("Unique hours:", sorted(df["hour"].unique()))
    print("Unique dates:", df[TIMESTAMP_COL].dt.date.nunique())

    print("MY DATA FRAME", df)
    

    return df



def build_hourly_profile_matrix(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    profile = (
        df.groupby([ENTITY_COL, "hour"])[metric]
        .mean()
        .unstack()
    )

    for h in range(24):
        if h not in profile.columns:
            profile[h] = np.nan

    profile = profile.reindex(columns=range(24))
    profile = profile.apply(lambda row: row.fillna(row.median()), axis=1)
    profile = profile.fillna(0)

    return profile


# Here, I want to perform my clustering
# I want to cluster via rcc_uers
def cluster_entities_by_profile(profile_df: pd.DataFrame, n_clusters: int):
    row_mean = profile_df.mean(axis=1)
    row_std = profile_df.std(axis=1).replace(0, 1)

    X = profile_df.sub(row_mean, axis=0).div(row_std, axis=0)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    labels = kmeans.fit_predict(X)

    clusters = pd.DataFrame({
        ENTITY_COL: profile_df.index,
        "cluster": labels
    })

    return clusters, X



# ANOMALIES
def detect_anomalies(profile_df: pd.DataFrame):

    features = pd.DataFrame({
        "mean": profile_df.mean(axis=1),
        "std": profile_df.std(axis=1),
        "max": profile_df.max(axis=1),
        "min": profile_df.min(axis=1),
        "range": profile_df.max(axis=1) - profile_df.min(axis=1),
    }, index=profile_df.index)

    X = StandardScaler().fit_transform(features.fillna(0))

    iso = IsolationForest(
        contamination=ANOMALY_CONTAMINATION,
        random_state=42,
        n_estimators=200
    )
    pred = iso.fit_predict(X)
    score = iso.decision_function(X)

    out = features.copy()
    out[ENTITY_COL] = out.index
    out["is_anomaly"] = pred == -1
    out["anomaly_score"] = score

    return out.sort_values(["is_anomaly", "anomaly_score"], ascending=[False, True])


# PLOTS
def plot_overall_hourly_profile(df: pd.DataFrame, metric: str, out_dir: str):
    s = df.groupby("hour")[metric].mean().reindex(range(24))

    plt.figure(figsize=(10, 4))
    plt.plot(range(24), s.values, marker="o")
    plt.xticks(range(24), [f"{h:02d}:00" for h in range(24)], rotation=45)
    plt.xlabel("Hour of day")
    plt.ylabel(metric)
    plt.title(f"Overall hourly profile: {metric}")
    plt.tight_layout()
    plt.savefig(Path(out_dir) / "overall_hourly_profile.png", dpi=200)
    plt.close()


def plot_cluster_profiles(profile_df: pd.DataFrame, clusters_df: pd.DataFrame, out_dir: str):
    merged = profile_df.copy()
    merged["cluster"] = clusters_df.set_index(ENTITY_COL)["cluster"]

    plt.figure(figsize=(10, 5))

    for c in sorted(merged["cluster"].unique()):

        mean_profile = merged[merged["cluster"] == c].drop(columns="cluster").mean(axis=0)
        plt.plot(range(24), mean_profile.values, marker="o", label=f"Cluster {c}")


    plt.xticks(range(24), [f"{h:02d}:00" for h in range(24)], rotation=45)
    plt.xlabel("Hour of day")
    plt.ylabel("Average metric value")
    plt.title("Mean hourly profile by cluster")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(out_dir) / "cluster_profiles.png", dpi=200)
    plt.close()


def plot_top_anomalies(anomalies_df: pd.DataFrame, out_dir: str, top_n: int = 15):

    top = anomalies_df[anomalies_df["is_anomaly"]].head(top_n)

    if len(top) == 0:
        return

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(top)), -top["anomaly_score"].values)
    plt.yticks(range(len(top)), top[ENTITY_COL].astype(str))
    plt.xlabel("Anomaly severity")
    plt.title("Top anomalous entities")
    plt.tight_layout()
    plt.savefig(Path(out_dir) / "top_anomalies.png", dpi=200)
    plt.close()


# INSIGHTS
def print_insights(df, profile_df, clusters_df, anomalies_df):


    print("\n" + "=" * 60)
    print("INSIGHTS")
    print("=" * 60)

    overall = df.groupby("hour")[METRIC].mean().reindex(range(24))
    peak_hour = int(overall.idxmax())
    low_hour = int(overall.idxmin())

    print(f"\nOverall {METRIC} peak hour: {peak_hour:02d}:00")
    print(f"Overall {METRIC} lowest hour: {low_hour:02d}:00")

    print("\nCluster sizes:")
    print(clusters_df["cluster"].value_counts().sort_index())

    merged = profile_df.copy()
    merged["cluster"] = clusters_df.set_index(ENTITY_COL)["cluster"]

    print("\nCluster behaviour:")
    for c in sorted(merged["cluster"].unique()):
        mean_profile = merged[merged["cluster"] == c].drop(columns="cluster").mean(axis=0)
        print(
            f"Cluster {c}: peak at {int(mean_profile.idxmax()):02d}:00, "
            f"low at {int(mean_profile.idxmin()):02d}:00"
        )

    print("\nTop anomalies:")
    print(anomalies_df[anomalies_df["is_anomaly"]].head(10)[[ENTITY_COL, "mean", "std", "range", "anomaly_score"]])



# MAIN
def main():
    Path(OUT_DIR).mkdir(exist_ok=True)

    df = load_and_prepare_data(INPUT_CSV)
    profile_df = build_hourly_profile_matrix(df, METRIC)
    clusters_df, _ = cluster_entities_by_profile(profile_df, N_CLUSTERS)
    anomalies_df = detect_anomalies(profile_df)

    print(profile_df)

    profile_df.to_csv(Path(OUT_DIR) / "hourly_profiles.csv")
    clusters_df.to_csv(Path(OUT_DIR) / "entity_clusters.csv", index=False)
    anomalies_df.to_csv(Path(OUT_DIR) / "anomalies.csv", index=False)

    plot_overall_hourly_profile(df, METRIC, OUT_DIR)
    plot_cluster_profiles(profile_df, clusters_df, OUT_DIR)
    plot_top_anomalies(anomalies_df, OUT_DIR)

    print_insights(df, profile_df, clusters_df, anomalies_df)

    print("\nSaved files:")
    print(f"- {OUT_DIR}/overall_hourly_profile.png")
    print(f"- {OUT_DIR}/cluster_profiles.png")
    print(f"- {OUT_DIR}/top_anomalies.png")


if __name__ == "__main__":
    main()