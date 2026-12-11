# =========================================================
# BÀI 3 - PHÂN CỤM DỮ LIỆU BỆNH NHÂN
# =========================================================

# =========================================================
# IMPORT THƯ VIỆN
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from mpl_toolkits.mplot3d import Axes3D

# =========================================================
# ĐỌC FILE CSV
# =========================================================

df = pd.read_csv(
    r"C:\Users\Admin\Downloads\patient_health_clustering.csv"
)

# =========================================================
# HIỂN THỊ DỮ LIỆU
# =========================================================

print("========== 5 DÒNG ĐẦU ==========")
print(df.head())

print("\n========== TÊN CỘT ==========")
print(df.columns)

# =========================================================
# CHỌN ĐẶC TRƯNG ĐÚNG
# =========================================================

X = df[[
    "glucose_mg_dl",
    "insulin_uU_ml",
    "bmi",
    "blood_pressure_mmHg",
    "age"
]]

# =========================================================
# CHUẨN HÓA DỮ LIỆU
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================================
# KMEANS
# =========================================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

# =========================================================
# GIÁ TRỊ TRUNG BÌNH TỪNG CỤM
# =========================================================

cluster_mean = df.groupby("Cluster")[[
    "glucose_mg_dl",
    "insulin_uU_ml",
    "bmi",
    "blood_pressure_mmHg",
    "age"
]].mean()

print("\n========== GIÁ TRỊ TRUNG BÌNH ==========")
print(cluster_mean)

# =========================================================
# XÁC ĐỊNH NHÓM NGUY CƠ TIỂU ĐƯỜNG
# =========================================================

risk_score = (
    cluster_mean["glucose_mg_dl"] +
    cluster_mean["insulin_uU_ml"] +
    cluster_mean["bmi"]
)

high_risk_cluster = risk_score.idxmax()

print("\n========== NHÓM NGUY CƠ CAO ==========")
print("Cluster:", high_risk_cluster)

# =========================================================
# GÁN NHÃN
# =========================================================

def assign_label(cluster):

    if cluster == high_risk_cluster:
        return "High Diabetes Risk"

    elif cluster == risk_score.sort_values().index[0]:
        return "Low Diabetes Risk"

    else:
        return "Medium Diabetes Risk"

df["Health_Label"] = df["Cluster"].apply(
    assign_label
)

# =========================================================
# HIỂN THỊ KẾT QUẢ
# =========================================================

print("\n========== KẾT QUẢ ==========")

print(df.head(20))

# =========================================================
# THỐNG KÊ
# =========================================================

print("\n========== THỐNG KÊ ==========")

print(
    df["Health_Label"].value_counts()
)

# =========================================================
# THÔNG TIN NHÓM NGUY CƠ CAO
# =========================================================

high_risk_data = df[
    df["Cluster"] == high_risk_cluster
]

print("\n========== THÔNG TIN NHÓM NGUY CƠ CAO ==========")

print(
    high_risk_data[[
        "glucose_mg_dl",
        "insulin_uU_ml",
        "bmi",
        "blood_pressure_mmHg",
        "age"
    ]].mean()
)

# =========================================================
# NHẬN XÉT
# =========================================================

print("\n========== NHẬN XÉT ==========")

print("""
Nhóm nguy cơ tiểu đường cao thường có:

- Glucose cao
- Insulin cao
- BMI cao
- Huyết áp cao
- Độ tuổi lớn hơn

=> Có nguy cơ mắc tiểu đường cao hơn.
""")

# =========================================================
# GIẢI PHÁP
# =========================================================

print("\n========== GIẢI PHÁP ==========")

print("""
1. Kiểm tra glucose định kỳ
2. Kiểm soát chế độ ăn
3. Tăng cường vận động
4. Giảm BMI
5. Theo dõi huyết áp
6. Theo dõi insulin thường xuyên
""")

# =========================================================
# LƯU FILE CSV
# =========================================================

output_path = (
    r"C:\Users\Admin\Downloads\patient_cluster_result.csv"
)

df.to_csv(
    output_path,
    index=False
)

print("\nĐã lưu file:")
print(output_path)

# =========================================================
# BIỂU ĐỒ CỘT
# =========================================================

cluster_counts = df["Health_Label"].value_counts()

plt.figure(figsize=(8,6))

plt.bar(
    cluster_counts.index,
    cluster_counts.values
)

plt.xlabel("Health Group")

plt.ylabel("Number of Patients")

plt.title("Patient Health Clustering")

plt.grid(axis='y')

plt.show()

# =========================================================
# BIỂU ĐỒ 3D
# =========================================================

fig = plt.figure(figsize=(10,8))

ax = fig.add_subplot(111, projection='3d')

labels = [
    "Low Diabetes Risk",
    "Medium Diabetes Risk",
    "High Diabetes Risk"
]

for label in labels:

    subset = df[
        df["Health_Label"] == label
    ]

    ax.scatter(
        subset["glucose_mg_dl"],
        subset["bmi"],
        subset["age"],
        label=label,
        s=60
    )

ax.set_xlabel("Glucose")

ax.set_ylabel("BMI")

ax.set_zlabel("Age")

ax.set_title(
    "3D K-Means Clustering of Patient Health Data"
)

ax.legend()

plt.show()