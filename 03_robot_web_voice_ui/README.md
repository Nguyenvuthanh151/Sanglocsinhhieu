# Robot hỗ trợ sàng lọc sinh hiệu

Prototype giao diện local cho mô hình `robot_yte_unsupervised_model.pkl`.

## Chức năng

- Giao diện web tỉ lệ 3:4, sáng, thân thiện.
- Backend dùng Python standard library `http.server`, không cần Flask.
- Khuôn mặt robot bằng CSS, đổi biểu cảm theo kết quả: ổn định, cần theo dõi, cảnh báo.
- Nhập 5 chỉ số sinh hiệu: nhịp tim, huyết áp, SpO₂, nhịp thở, nhiệt độ.
- Tự đổi nhiệt độ Fahrenheit sang Celsius nếu giá trị > 60.
- Lọc lỗi cảm biến/nhập liệu theo ngưỡng mô hình.
- Dùng `StandardScaler`, `KMeans`, `IsolationForest` trong file `.pkl` để sàng lọc.
- Trò chuyện với robot qua Ollama local nếu có.
- Nhận giọng nói và đọc phản hồi bằng Web Speech API của trình duyệt.

## Chạy app

Nếu máy đã có `scikit-learn`, `numpy`, `joblib` thì có thể chạy ngay. Nếu chưa có, cài bằng `requirements.txt`.

```bash
cd robot_screening_ui
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

Mở trình duyệt tại:

```text
http://127.0.0.1:5000
```

## Kết nối Ollama local

App vẫn chạy nếu không có Ollama. Khi không có Ollama, robot chỉ trả lời hội thoại cơ bản và vẫn sàng lọc bằng model.

Nếu có Ollama:

```bash
ollama serve
ollama pull llama3.2:1b
```

Chạy app với model mong muốn:

```bash
# Windows PowerShell
$env:OLLAMA_MODEL="llama3.2:1b"; python app.py

# macOS/Linux
OLLAMA_MODEL="llama3.2:1b" python app.py
```

Có thể đổi URL Ollama:

```bash
OLLAMA_URL="http://localhost:11434" python app.py
```

## Lưu ý y tế

Ứng dụng chỉ đưa ra kết quả sàng lọc sơ bộ. Không dùng để kết luận chẩn đoán, không thay thế bác sĩ, không kê đơn hoặc quyết định điều trị.

## Lưu ý bảo mật

File `.pkl`/pickle chỉ nên load khi bạn tin tưởng nguồn file. Không load pickle không rõ nguồn gốc.

## Giọng nói tiếng Việt

Giao diện đã cấu hình Web Speech API với ngôn ngữ `vi-VN` cho cả text-to-speech và speech-to-text. Nên chạy bằng Chrome hoặc Edge. Nếu hệ điều hành/trình duyệt chưa cài voice tiếng Việt, robot sẽ báo fallback và có thể đọc bằng giọng mặc định của máy.

