# Robot Sàng Lọc Sinh Hiệu

Hệ thống AI hỗ trợ sàng lọc y tế — phân loại bệnh nhân dựa trên các dấu hiệu sinh tồn (nhịp tim, huyết áp, SpO2, nhịp thở, nhiệt độ) bằng học không giám sát (unsupervised learning).

## Kiến trúc

```
01_model_training/       # Huấn luyện mô hình KMeans + Isolation Forest
02_dashboard_bac_si/     # Dashboard phân tích cho bác sĩ (Tkinter)
03_robot_web_voice_ui/   # Giao diện web + giọng nói cho bệnh nhân
04_screenshots/          # Ảnh chụp màn hình hệ thống
```

## 1. Huấn luyện mô hình (`01_model_training/`)

- **Input:** File Excel dữ liệu sinh hiệu bệnh nhân
- **Features:** `heart_rate`, `blood_pressure`, `oxygen_saturation`, `respiratory_rate`, `temperature`
- **Thuật toán:** KMeans clustering (k=3) + Isolation Forest (anomaly detection)
- **Output:** File `.pkl` chứa scaler, kmeans, isolation_forest, PCA transformers

## 2. Dashboard bác sĩ (`02_dashboard_bac_si/`)

Giao diện Tkinter desktop với:
- Chọn số cụm K (2-10) tự động hoặc thủ công
- PCA scatter 2D/3D với centroid
- 8 biểu đồ phân tích (Elbow, Silhouette, boxplot, heatmap, violin, ...)
- Hiển thị metrics: Silhouette, Davies-Bouldin, Calinski-Harabasz

## 3. Robot Web/Voice UI (`03_robot_web_voice_ui/`)

Giao diện web tương tác dạng điện thoại với:

- **Nhập liệu:** Form 5 chỉ số sinh hiệu + nút Demo
- **Kết quả:** Phân nhóm nguy cơ, phát hiện bất thường, điểm nguy cơ
- **Robot mặt CSS:** Đổi biểu cảm (vui/lo lắng/cảnh báo) theo kết quả
- **Chat AI:** Tích hợp Ollama LLM (local) + fallback rule-based
- **Giọng nói:** Web Speech API — nhập liệu bằng giọng nói tiếng Việt, robot đọc kết quả

### Chạy UI

```bash
cd 03_robot_web_voice_ui
pip install -r requirements.txt
python app.py
```

Mở trình duyệt tại `http://localhost:5500`.

## Yêu cầu

- Python 3.8+
- (Tùy chọn) Ollama với model `llama3.2:1b` cho tính năng chat

## Lưu ý

Hệ thống chỉ hỗ trợ sàng lọc — không thay thế chẩn đoán y tế. Quyết định cuối cùng thuộc về bác sĩ.
