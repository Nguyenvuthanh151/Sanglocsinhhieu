import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")


# =========================================================
# 1. ĐỌC DATASET
# =========================================================

file_path = r"D:\CVD_Vital_SIgns.xlsx"

if not os.path.exists(file_path):
    raise FileNotFoundError(f"Không tìm thấy file: {file_path}")

df = pd.read_excel(file_path)

# Chuẩn hóa tên cột
df.columns = df.columns.str.strip().str.lower()

print("\n========== THÔNG TIN DATASET BAN ĐẦU ==========")
print(df.head())
print(df.info())
print("\nTên cột:")
print(df.columns.tolist())


# =========================================================
# 2. KIỂM TRA CỘT CẦN THIẾT
# =========================================================

required_features = [
    "heart_rate",
    "blood_pressure",
    "oxygen_saturation",
    "respiratory_rate",
    "temperature"
]

for col in required_features:
    if col not in df.columns:
        raise ValueError(f"Thiếu cột bắt buộc: {col}")

# Giữ label gốc lại để đối chiếu sau, KHÔNG dùng train
if "label" in df.columns:
    original_label = df["label"].copy()
else:
    original_label = None


# =========================================================
# 3. CHỈ CHỌN CỘT SỨC KHỎE ĐỂ TRAIN
# =========================================================

data = df.copy()

# Ép dữ liệu về số
for col in required_features:
    data[col] = pd.to_numeric(data[col], errors="coerce")

print("\n========== KIỂM TRA MISSING VALUE ==========")
print(data[required_features].isnull().sum())

# Xóa dòng bị thiếu dữ liệu ở các cột train
data = data.dropna(subset=required_features).copy()


# =========================================================
# 4. XỬ LÝ NHIỆT ĐỘ FAHRENHEIT NẾU CÓ
# =========================================================
# Nếu temperature > 45 và <= 110 thì xem là độ F và đổi sang độ C

fahrenheit_mask = (data["temperature"] > 45) & (data["temperature"] <= 110)
fahrenheit_count = fahrenheit_mask.sum()

data.loc[fahrenheit_mask, "temperature"] = (
    data.loc[fahrenheit_mask, "temperature"] - 32
) * 5 / 9

print(f"\nSố dòng nhiệt độ Fahrenheit đã đổi sang Celsius: {fahrenheit_count}")


# =========================================================
# 5. LỌC LỖI DỮ LIỆU / LỖI CẢM BIẾN
# =========================================================
# Đây là lọc lỗi kỹ thuật, không phải lọc ca bệnh nguy cơ.

before_clean = len(data)

condition_clean = (
    (data["heart_rate"].between(30, 220)) &
    (data["blood_pressure"].between(50, 260)) &
    (data["oxygen_saturation"].between(50, 100)) &
    (data["respiratory_rate"].between(4, 80)) &
    (data["temperature"].between(30, 43))
)

data_clean = data[condition_clean].copy()
after_clean = len(data_clean)

print("\n========== LỌC DỮ LIỆU ==========")
print(f"Số dòng ban đầu      : {before_clean}")
print(f"Số dòng sau khi lọc  : {after_clean}")
print(f"Số dòng bị loại      : {before_clean - after_clean}")


# =========================================================
# 6. TẠO CỜ BẤT THƯỜNG ĐỂ GIẢI THÍCH SAU TRAIN
# =========================================================
# Phần này KHÔNG dùng làm nhãn train.
# Chỉ dùng để giải thích cụm sau khi K-Means đã học xong.

data_clean["abn_heart_rate"] = (
    (data_clean["heart_rate"] < 60) |
    (data_clean["heart_rate"] > 100)
).astype(int)

data_clean["abn_blood_pressure"] = (
    (data_clean["blood_pressure"] < 90) |
    (data_clean["blood_pressure"] >= 140)
).astype(int)

data_clean["abn_oxygen_saturation"] = (
    data_clean["oxygen_saturation"] < 95
).astype(int)

data_clean["abn_respiratory_rate"] = (
    (data_clean["respiratory_rate"] < 12) |
    (data_clean["respiratory_rate"] > 25)
).astype(int)

data_clean["abn_temperature"] = (
    (data_clean["temperature"] < 36) |
    (data_clean["temperature"] >= 38)
).astype(int)

data_clean["abnormal_count"] = (
    data_clean["abn_heart_rate"] +
    data_clean["abn_blood_pressure"] +
    data_clean["abn_oxygen_saturation"] +
    data_clean["abn_respiratory_rate"] +
    data_clean["abn_temperature"]
)

# Điểm nguy cơ dùng để đặt tên cụm sau train
data_clean["risk_score"] = (
    data_clean["abn_heart_rate"] * 1.0 +
    data_clean["abn_blood_pressure"] * 1.0 +
    data_clean["abn_oxygen_saturation"] * 1.5 +
    data_clean["abn_respiratory_rate"] * 1.0 +
    data_clean["abn_temperature"] * 1.5
)


# =========================================================
# 7. CHUẨN BỊ DỮ LIỆU TRAIN KHÔNG GIÁM SÁT
# =========================================================

X = data_clean[required_features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n========== DỮ LIỆU ĐƯA VÀO TRAIN ==========")
print(X.head())
print(f"Kích thước X: {X.shape}")


# =========================================================
# 8. TRAIN K-MEANS
# =========================================================

k = 3

kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

data_clean["cluster"] = kmeans.fit_predict(X_scaled)

sil_score = silhouette_score(X_scaled, data_clean["cluster"])

print("\n========== KẾT QUẢ K-MEANS ==========")
print(f"Số cụm K: {k}")
print(f"Silhouette Score: {sil_score:.4f}")
print("\nSố lượng mẫu từng cụm:")
print(data_clean["cluster"].value_counts().sort_index())


# =========================================================
# 9. TRAIN ISOLATION FOREST PHÁT HIỆN CA BẤT THƯỜNG
# =========================================================

iso = IsolationForest(
    n_estimators=200,
    contamination=0.02,
    random_state=42
)

data_clean["isolation_result"] = iso.fit_predict(X_scaled)

# -1 là bất thường, 1 là bình thường
data_clean["anomaly"] = data_clean["isolation_result"].map({
    1: 0,
    -1: 1
})

print("\n========== KẾT QUẢ ISOLATION FOREST ==========")
print("0 = bình thường, 1 = bất thường")
print(data_clean["anomaly"].value_counts().sort_index())


# =========================================================
# 10. SAU KHI TRAIN XONG MỚI CHIA LABEL MỚI CHO CỤM
# =========================================================
# Cụm có risk_score trung bình thấp nhất  -> Ổn định
# Cụm có risk_score trung bình trung bình -> Cần theo dõi
# Cụm có risk_score trung bình cao nhất   -> Nguy cơ cao

cluster_risk = data_clean.groupby("cluster")["risk_score"].mean().sort_values()

cluster_name_map = {}

cluster_name_map[cluster_risk.index[0]] = "Ổn định"
cluster_name_map[cluster_risk.index[1]] = "Cần theo dõi"
cluster_name_map[cluster_risk.index[2]] = "Nguy cơ cao"

data_clean["cluster_label"] = data_clean["cluster"].map(cluster_name_map)

# Kết luận sàng lọc cuối cùng
def screening_decision(row):
    if row["anomaly"] == 1:
        return "Ca bất thường - ưu tiên sàng lọc"
    elif row["cluster_label"] == "Nguy cơ cao":
        return "Nguy cơ cao - cần kiểm tra"
    elif row["cluster_label"] == "Cần theo dõi":
        return "Cần theo dõi thêm"
    else:
        return "Ổn định"

data_clean["screening_result"] = data_clean.apply(screening_decision, axis=1)

print("\n========== GÁN LABEL MỚI SAU TRAIN ==========")
print(data_clean["cluster_label"].value_counts())
print("\nKết luận sàng lọc:")
print(data_clean["screening_result"].value_counts())


# =========================================================
# 11. PHÂN TÍCH TRUNG BÌNH TỪNG CỤM
# =========================================================

cluster_summary = data_clean.groupby(["cluster", "cluster_label"])[required_features + [
    "abnormal_count",
    "risk_score",
    "anomaly"
]].mean().round(3)

print("\n========== TRUNG BÌNH TỪNG CỤM ==========")
print(cluster_summary)


# =========================================================
# 12. ĐỐI CHIẾU VỚI LABEL GỐC NẾU DATASET CÓ
# =========================================================
# Label gốc chỉ dùng sau train, không dùng trong mô hình.

if "label" in data_clean.columns:
    print("\n========== ĐỐI CHIẾU CLUSTER VỚI LABEL GỐC ==========")
    print(pd.crosstab(data_clean["cluster_label"], data_clean["label"]))

    print("\n========== ĐỐI CHIẾU ANOMALY VỚI LABEL GỐC ==========")
    print(pd.crosstab(data_clean["anomaly"], data_clean["label"]))


# =========================================================
# 13. PCA GIẢM CHIỀU ĐỂ VẼ BIỂU ĐỒ
# =========================================================

pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_scaled)

data_clean["PCA1"] = X_pca_2d[:, 0]
data_clean["PCA2"] = X_pca_2d[:, 1]

pca_3d = PCA(n_components=3)
X_pca_3d = pca_3d.fit_transform(X_scaled)

data_clean["PCA3_1"] = X_pca_3d[:, 0]
data_clean["PCA3_2"] = X_pca_3d[:, 1]
data_clean["PCA3_3"] = X_pca_3d[:, 2]


# =========================================================
# 14. VẼ BIỂU ĐỒ PCA 2D THEO CỤM
# =========================================================

plt.figure(figsize=(10, 7))

for label_name in data_clean["cluster_label"].unique():
    subset = data_clean[data_clean["cluster_label"] == label_name]
    plt.scatter(
        subset["PCA1"],
        subset["PCA2"],
        s=12,
        alpha=0.6,
        label=label_name
    )

plt.title("PCA 2D - Phân cụm bệnh nhân bằng K-Means")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("pca_2d_kmeans.png", dpi=300)
plt.show()


# =========================================================
# 15. VẼ BIỂU ĐỒ PCA 2D THEO CA BẤT THƯỜNG
# =========================================================

plt.figure(figsize=(10, 7))

normal = data_clean[data_clean["anomaly"] == 0]
anomaly = data_clean[data_clean["anomaly"] == 1]

plt.scatter(
    normal["PCA1"],
    normal["PCA2"],
    s=10,
    alpha=0.4,
    label="Bình thường"
)

plt.scatter(
    anomaly["PCA1"],
    anomaly["PCA2"],
    s=25,
    alpha=0.9,
    label="Ca bất thường"
)

plt.title("PCA 2D - Phát hiện ca bất thường bằng Isolation Forest")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("pca_2d_anomaly.png", dpi=300)
plt.show()


# =========================================================
# 16. VẼ BIỂU ĐỒ 3D
# =========================================================

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

for label_name in data_clean["cluster_label"].unique():
    subset = data_clean[data_clean["cluster_label"] == label_name]
    ax.scatter(
        subset["PCA3_1"],
        subset["PCA3_2"],
        subset["PCA3_3"],
        s=10,
        alpha=0.5,
        label=label_name
    )

ax.set_title("PCA 3D - Phân cụm bệnh nhân")
ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
ax.set_zlabel("PCA 3")
ax.legend()
plt.tight_layout()
plt.savefig("pca_3d_kmeans.png", dpi=300)
plt.show()


# =========================================================
# 17. BIỂU ĐỒ SỐ LƯỢNG MẪU THEO CỤM
# =========================================================

cluster_counts = data_clean["cluster_label"].value_counts()

plt.figure(figsize=(8, 6))
plt.bar(cluster_counts.index, cluster_counts.values)
plt.title("Số lượng bệnh nhân theo từng cụm")
plt.xlabel("Nhóm bệnh nhân")
plt.ylabel("Số lượng")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("cluster_counts.png", dpi=300)
plt.show()


# =========================================================
# 18. LƯU FILE KẾT QUẢ
# =========================================================

output_excel = r"D:\CVD_Vital_Signs_Result.xlsx"
output_csv = r"D:\CVD_Vital_Signs_Result.csv"

# File xuất mô hình để nộp kèm source code hoặc dùng lại cho web/app
model_export_path = r"D:\robot_yte_unsupervised_model.pkl"
model_info_path = r"D:\robot_yte_model_info.json"

data_clean.to_excel(output_excel, index=False)
data_clean.to_csv(output_csv, index=False, encoding="utf-8-sig")


# =========================================================
# 19. XUẤT FILE MÔ HÌNH ĐÃ TRAIN
# =========================================================
# File .pkl chứa toàn bộ thành phần cần để dự đoán lại:
# - scaler: chuẩn hóa dữ liệu
# - kmeans: phân cụm bệnh nhân
# - isolation_forest: phát hiện bất thường
# - pca_2d, pca_3d: trực quan hóa
# - cluster_name_map: tên cụm sau khi train
# - features: danh sách cột đầu vào

model_package = {
    "project_name": "Robot Hỗ Trợ Sàng Lọc Bệnh Truyền Nhiễm",
    "model_type": "Unsupervised Learning",
    "features": required_features,
    "scaler": scaler,
    "kmeans": kmeans,
    "isolation_forest": iso,
    "pca_2d": pca_2d,
    "pca_3d": pca_3d,
    "cluster_name_map": cluster_name_map,
    "k": k,
    "silhouette_score": float(sil_score),
    "cleaning_rules": {
        "heart_rate": "30 - 220",
        "blood_pressure": "50 - 260",
        "oxygen_saturation": "50 - 100",
        "respiratory_rate": "4 - 80",
        "temperature_celsius": "30 - 43"
    },
    "abnormal_rules": {
        "heart_rate": "< 60 hoặc > 100",
        "blood_pressure": "< 90 hoặc >= 140",
        "oxygen_saturation": "< 95",
        "respiratory_rate": "< 12 hoặc > 25",
        "temperature": "< 36 hoặc >= 38"
    }
}

joblib.dump(model_package, model_export_path)

model_info = {
    "project_name": model_package["project_name"],
    "model_type": model_package["model_type"],
    "features": required_features,
    "model_file": model_export_path,
    "result_excel": output_excel,
    "result_csv": output_csv,
    "rows_before_clean": int(before_clean),
    "rows_after_clean": int(after_clean),
    "rows_removed": int(before_clean - after_clean),
    "fahrenheit_converted": int(fahrenheit_count),
    "k": int(k),
    "silhouette_score": float(sil_score),
    "cluster_name_map": {str(key): value for key, value in cluster_name_map.items()},
    "cluster_counts": {str(key): int(value) for key, value in data_clean["cluster_label"].value_counts().items()},
    "screening_result_counts": {str(key): int(value) for key, value in data_clean["screening_result"].value_counts().items()},
    "anomaly_counts": {str(key): int(value) for key, value in data_clean["anomaly"].value_counts().items()},
    "export_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
}

with open(model_info_path, "w", encoding="utf-8") as f:
    json.dump(model_info, f, ensure_ascii=False, indent=4)

print("\n========== ĐÃ LƯU KẾT QUẢ ==========")
print(f"Excel: {output_excel}")
print(f"CSV  : {output_csv}")
print(f"Model: {model_export_path}")
print(f"Info : {model_info_path}")

print("\nCác ảnh biểu đồ đã lưu:")
print("pca_2d_kmeans.png")
print("pca_2d_anomaly.png")
print("pca_3d_kmeans.png")
print("cluster_counts.png")

print("\n========== HOÀN THÀNH TRAIN ==========")
