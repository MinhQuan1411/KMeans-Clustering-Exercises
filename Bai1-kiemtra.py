# =========================================
# IMPORT THƯ VIỆN
# =========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =========================================
# ĐỌC DỮ LIỆU EXCEL
# =========================================

df = pd.read_excel(
    r"C:\Users\Admin\Downloads\energy_consumption_dataset.csv"
)

print("5 dòng đầu:")
print(df.head())

# =========================================
# KIỂM TRA TÊN CỘT
# =========================================

print("\nTên các cột:")
print(df.columns)

# =========================================
# CHỌN ĐẶC TRƯNG
# =========================================

X = df[[
    "Energy_kWh",
    "Temperature_C",
    "Time_Hour"
]]

# =========================================
# CHUẨN HÓA DỮ LIỆU
# =========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================
# K-MEANS CLUSTERING
# =========================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

# =========================================
# TÍNH TRUNG BÌNH ĐIỆN NĂNG
# =========================================

cluster_mean = df.groupby("Cluster")["Energy_kWh"].mean()

print("\nTrung bình điện năng từng cụm:")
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
        return "Low"

    elif cluster == medium_cluster:
        return "Medium"

    else:
        return "High"

df["Predicted_Label"] = df["Cluster"].apply(assign_label)

# =========================================
# HIỂN THỊ KẾT QUẢ
# =========================================

print("\nKết quả phân cụm:")
print(df.head(20))

# =========================================
# LƯU FILE CSV
# =========================================

output_path = r"C:\Users\Admin\Downloads\energy_cluster_result.csv"

df.to_csv(
    output_path,
    index=False
)

print("\nĐã lưu file:")
print(output_path)

# =========================================
# THỐNG KÊ NHÃN
# =========================================

print("\nSố lượng từng mức tiêu thụ:")
print(df["Predicted_Label"].value_counts())

# =========================================
# VẼ BIỂU ĐỒ
# =========================================

plt.figure(figsize=(10, 6))

for label in ["Low", "Medium", "High"]:

    subset = df[df["Predicted_Label"] == label]

    plt.scatter(
        subset["Time_Hour"],
        subset["Energy_kWh"],
        label=label,
        s=80
    )

plt.xlabel("Time Hour")
plt.ylabel("Energy Consumption (kWh)")
plt.title("K-Means Energy Consumption Clustering")

plt.legend()

plt.grid(True)

plt.show()