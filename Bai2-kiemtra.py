# =========================================
# BÀI 2 - PHÂN CỤM HÀNH VI LÁI XE ĐIỆN
# =========================================

# =========================================
# IMPORT THƯ VIỆN
# =========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =========================================
# ĐỌC FILE CSV
# =========================================

df = pd.read_csv(
    r"C:\Users\Admin\Downloads\ev_driving_behavior.csv"
)

# =========================================
# HIỂN THỊ DỮ LIỆU
# =========================================

print("========== 5 DÒNG ĐẦU ==========")
print(df.head())

print("\n========== TÊN CỘT ==========")
print(df.columns)

# =========================================
# CHỌN ĐẶC TRƯNG ĐÚNG
# =========================================

X = df[[
    "avg_speed_kmh",
    "avg_acceleration_ms2",
    "hard_braking_frequency",
    "charge_discharge_cycles",
    "battery_capacity_loss_per_1000km"
]]

# =========================================
# CHUẨN HÓA DỮ LIỆU
# =========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================
# K-MEANS
# =========================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

# =========================================
# TÍNH ĐỘ CHAI PIN TRUNG BÌNH
# =========================================

cluster_mean = df.groupby("Cluster")[
    "battery_capacity_loss_per_1000km"
].mean()

print("\n========== ĐỘ CHAI PIN TRUNG BÌNH ==========")
print(cluster_mean)

# =========================================
# SẮP XẾP CỤM
# =========================================

sorted_clusters = cluster_mean.sort_values()

low_cluster = sorted_clusters.index[0]
medium_cluster = sorted_clusters.index[1]
high_cluster = sorted_clusters.index[2]

# =========================================
# GÁN NHÃN
# =========================================

def assign_label(cluster):

    if cluster == low_cluster:
        return "Battery Healthy"

    elif cluster == medium_cluster:
        return "Moderate Wear"

    else:
        return "High Degradation"

df["Driving_Behavior_Label"] = df["Cluster"].apply(
    assign_label
)

# =========================================
# HIỂN THỊ KẾT QUẢ
# =========================================

print("\n========== KẾT QUẢ ==========")

print(df.head(20))

# =========================================
# THỐNG KÊ NHÃN
# =========================================

print("\n========== THỐNG KÊ ==========")

print(
    df["Driving_Behavior_Label"].value_counts()
)

# =========================================
# CỤM CHAI PIN CAO NHẤT
# =========================================

worst_cluster = cluster_mean.idxmax()

worst_data = df[
    df["Cluster"] == worst_cluster
]

print("\n========== NHÓM CHAI PIN CAO NHẤT ==========")

print("Cluster:", worst_cluster)

print("\nThông số trung bình:")

print(
    worst_data[[
        "avg_speed_kmh",
        "avg_acceleration_ms2",
        "hard_braking_frequency",
        "charge_discharge_cycles",
        "battery_capacity_loss_per_1000km"
    ]].mean()
)

# =========================================
# NHẬN XÉT
# =========================================

print("\n========== NHẬN XÉT ==========")

print("""
Nhóm có mức chai pin cao thường có:

- Tốc độ lái cao
- Tăng tốc mạnh
- Phanh gấp thường xuyên
- Sạc xả pin nhiều lần

=> Làm nhiệt độ pin tăng nhanh
=> Pin suy giảm tuổi thọ nhanh hơn
""")

# =========================================
# ĐỀ XUẤT GIẢI PHÁP
# =========================================

print("\n========== GIẢI PHÁP ==========")

print("""
1. Hạn chế tăng tốc đột ngột
2. Giảm phanh gấp
3. Duy trì tốc độ ổn định
4. Không sạc pin quá thường xuyên
5. Tránh để pin quá nóng
6. Sử dụng chế độ ECO khi di chuyển
""")

# =========================================
# LƯU FILE CSV
# =========================================

output_path = r"C:\Users\Admin\Downloads\ev_battery_cluster_result.csv"

df.to_csv(
    output_path,
    index=False
)

print("\nĐã lưu file:")
print(output_path)

# =========================================
# BIỂU ĐỒ
# =========================================

plt.figure(figsize=(10,6))

labels = [
    "Battery Healthy",
    "Moderate Wear",
    "High Degradation"
]

for label in labels:

    subset = df[
        df["Driving_Behavior_Label"] == label
    ]

    plt.scatter(
        subset["avg_speed_kmh"],
        subset["battery_capacity_loss_per_1000km"],
        label=label,
        s=80
    )

plt.xlabel("Average Speed (km/h)")

plt.ylabel("Battery Capacity Loss (%)")

plt.title(
    "K-Means Clustering for EV Battery Degradation"
)

plt.legend()

plt.grid(True)

plt.show()