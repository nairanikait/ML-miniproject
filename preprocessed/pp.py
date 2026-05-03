import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("dataset/public_transport_delays.csv")

# 1. Sparsity — fill missing event_type
df["event_type"] = df["event_type"].fillna("No_Event")

# 2. Clustering for high-cardinality station/route columns
for col in ["origin_station", "destination_station", "route_id"]:
    stats = df.groupby(col)["actual_arrival_delay_min"].agg(["mean", "std", "count"]).reset_index()
    stats.columns = [col, "delay_mean", "delay_std", "delay_count"]
    stats["delay_std"] = stats["delay_std"].fillna(0)
    km = KMeans(n_clusters=5, random_state=42, n_init=10)
    stats[f"{col}_cluster"] = km.fit_predict(stats[["delay_mean", "delay_std", "delay_count"]])
    df = df.merge(stats[[col, f"{col}_cluster"]], on=col, how="left")

df.drop(columns=["origin_station", "destination_station", "route_id"], inplace=True)

# 3. Extract scheduled_duration_min from scheduled times
df["scheduled_departure"] = pd.to_datetime(df["scheduled_departure"], format="%H:%M:%S")
df["scheduled_arrival"]   = pd.to_datetime(df["scheduled_arrival"],   format="%H:%M:%S")
df["scheduled_duration_min"] = (df["scheduled_arrival"] - df["scheduled_departure"]).dt.total_seconds() / 60
df["scheduled_duration_min"] = df["scheduled_duration_min"].apply(lambda x: x + 1440 if x < 0 else x)
df.drop(columns=["scheduled_departure", "scheduled_arrival"], inplace=True)

# 4. Cyclical temporal features
df["date"] = pd.to_datetime(df["date"])
df["time"] = pd.to_datetime(df["time"], format="%H:%M:%S")

df["hour_sin"]  = np.sin(2 * np.pi * df["time"].dt.hour  / 24)
df["hour_cos"]  = np.cos(2 * np.pi * df["time"].dt.hour  / 24)
df["month_sin"] = np.sin(2 * np.pi * df["date"].dt.month / 12)
df["month_cos"] = np.cos(2 * np.pi * df["date"].dt.month / 12)

df.drop(columns=["date", "time"], inplace=True)

# 5. One-Hot Encoding
df = pd.get_dummies(df, columns=["transport_type", "season", "event_type",
                                  "weather_condition"], drop_first=False)

# 6. Standard Scaling
scale_cols = ["traffic_congestion_index", "wind_speed_kmh", "temperature_C",
              "humidity_percent", "precipitation_mm", "event_attendance_est",
              "scheduled_duration_min"]

scaler = StandardScaler()
df[scale_cols] = scaler.fit_transform(df[scale_cols])

# Targets & features
X = df.drop(columns=["trip_id", "delayed", "actual_arrival_delay_min", "actual_departure_delay_min"])
y_clf = df["delayed"]
y_reg = df["actual_arrival_delay_min"]

# 4. Class imbalance warning
counts = y_clf.value_counts()
ratio  = counts.min() / counts.max()
if ratio < 0.5:
    print(f"[WARNING] Class imbalance — ratio {ratio:.2f} ({counts.to_dict()}). "
          f"Consider class_weight='balanced' or oversampling.")

# Save preprocessed dataset
preprocessed = X.copy()
preprocessed["delayed"] = y_clf
preprocessed["actual_arrival_delay_min"] = y_reg

preprocessed.to_csv("preprocessed/public_transport_preprocessed.csv", index=False)
