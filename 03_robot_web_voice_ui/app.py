from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from model_service import VitalScreeningModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = os.environ.get("ROBOT_MODEL_PATH", str(BASE_DIR / "model" / "robot_yte_unsupervised_model.pkl"))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:1b")
HOST = os.environ.get("ROBOT_HOST", "127.0.0.1")
PORT = int(os.environ.get("ROBOT_PORT", "5000"))

model = VitalScreeningModel(MODEL_PATH)

MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
}


def json_request(url: str, payload: Dict[str, Any] | None = None, timeout: float = 1.0) -> Dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_available() -> bool:
    try:
        urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=0.8).close()
        return True
    except Exception:
        return False


def fallback_robot_reply(message: str, last_result: Dict[str, Any] | None) -> str:
    m = (message or "").lower()
    if last_result and last_result.get("valid"):
        result = last_result.get("screening_result", "chưa rõ")
        reasons = last_result.get("abnormal_reasons") or []
        detail = " ".join(reasons[:3]) if reasons else "Các chỉ số không có dấu hiệu vượt ngưỡng tham chiếu rõ ràng."
        return (
            f"Kết quả sàng lọc sơ bộ hiện tại là: {result}. {detail} "
            "Kết quả này không phải chẩn đoán cuối cùng; bác sĩ sẽ là người kết luận."
        )
    if any(k in m for k in ["xin chào", "chào", "hello", "hi"]):
        return "Xin chào. Tôi là robot hỗ trợ sàng lọc sinh hiệu. Bạn hãy nhập nhịp tim, huyết áp, SpO₂, nhịp thở và nhiệt độ để tôi đánh giá sơ bộ."
    if any(k in m for k in ["cần", "nhập", "thông tin", "hỏi"]):
        return "Tôi cần 5 thông tin: nhịp tim, huyết áp, SpO₂, nhịp thở và nhiệt độ. Sau đó tôi sẽ phân nhóm nguy cơ bằng mô hình đã huấn luyện."
    return "Hiện chưa kết nối được Ollama local nên tôi chỉ hỗ trợ hội thoại cơ bản. Bạn hãy nhập đủ 5 chỉ số sinh hiệu để tôi sàng lọc sơ bộ."


class Handler(BaseHTTPRequestHandler):
    server_version = "RobotVitalUI/1.0"

    def _send(self, status: int, body: bytes, content_type: str = "application/octet-stream") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        try:
            return json.loads(raw)
        except Exception:
            return {}

    def do_GET(self) -> None:
        if self.path == "/api/status":
            return self._json({
                "model_loaded": True,
                "model_info": model.info(),
                "ollama_available": ollama_available(),
                "ollama_model": OLLAMA_MODEL,
            })

        path = self.path.split("?", 1)[0]
        if path == "/":
            file_path = BASE_DIR / "index.html"
        else:
            safe = path.lstrip("/")
            file_path = BASE_DIR / safe

        try:
            file_path = file_path.resolve()
            if BASE_DIR not in file_path.parents and file_path != BASE_DIR:
                return self._send(403, b"Forbidden", "text/plain")
            if not file_path.exists() or not file_path.is_file():
                return self._send(404, b"Not found", "text/plain")
            self._send(200, file_path.read_bytes(), MIME.get(file_path.suffix, "application/octet-stream"))
        except Exception as e:
            self._send(500, str(e).encode("utf-8"), "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        if self.path == "/api/predict":
            payload = self._read_json()
            output = model.predict(payload)
            return self._json(output.__dict__)

        if self.path == "/api/chat":
            payload = self._read_json()
            message = str(payload.get("message", "")).strip()
            history: List[Dict[str, str]] = payload.get("history") or []
            last_result = payload.get("last_result")

            if not ollama_available():
                return self._json({"reply": fallback_robot_reply(message, last_result), "ollama_available": False})

            system_prompt = (
                "Bạn là robot y tế hỗ trợ sàng lọc sinh hiệu tại bệnh viện. "
                "Bạn chỉ hỏi thông tin cần thiết và giải thích kết quả sàng lọc sơ bộ. "
                "Không được khẳng định chẩn đoán bệnh cuối cùng. "
                "Luôn nhắc rằng bác sĩ là người đưa ra kết luận cuối. "
                "Không kê đơn, không đưa phác đồ điều trị. "
                "Dữ liệu chính gồm nhịp tim, huyết áp, SpO2, nhịp thở, nhiệt độ. "
                "Trả lời ngắn, rõ, thân thiện, bằng tiếng Việt."
            )
            if last_result:
                system_prompt += f"\nKết quả model gần nhất: {last_result}"

            messages = [{"role": "system", "content": system_prompt}]
            for item in history[-8:]:
                if item.get("role") in ("user", "assistant"):
                    messages.append({"role": item["role"], "content": str(item.get("content", ""))[:1200]})
            messages.append({"role": "user", "content": message})

            try:
                data = json_request(
                    f"{OLLAMA_URL}/api/chat",
                    {"model": OLLAMA_MODEL, "messages": messages, "stream": False},
                    timeout=25,
                )
                reply = data.get("message", {}).get("content", "Tôi chưa tạo được phản hồi.")
                return self._json({"reply": reply, "ollama_available": True})
            except Exception:
                return self._json({"reply": fallback_robot_reply(message, last_result), "ollama_available": False})

        return self._send(404, b"Not found", "text/plain")

    def log_message(self, fmt: str, *args: Any) -> None:
        print("[RobotUI] " + fmt % args)


if __name__ == "__main__":
    print(f"Robot UI đang chạy tại http://{HOST}:{PORT}")
    print(f"Model: {MODEL_PATH}")
    print(f"Ollama: {OLLAMA_URL} | model={OLLAMA_MODEL}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()

