"""Model service for Robot Vital Signs Screening UI.

This module loads a trusted local pickle/joblib model package and exposes
prediction helpers for Flask routes.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np


@dataclass
class ScreeningOutput:
    valid: bool
    message: str
    features: Dict[str, float]
    cluster: int | None = None
    cluster_label: str | None = None
    anomaly: bool | None = None
    abnormal_count: int | None = None
    abnormal_reasons: List[str] | None = None
    risk_score: float | None = None
    screening_result: str | None = None
    robot_mood: str | None = None
    model_info: Dict[str, Any] | None = None


class VitalScreeningModel:
    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Không tìm thấy model: {model_path}")
        # Pickle/joblib must only be loaded from trusted source.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.bundle = joblib.load(model_path)

        self.features: List[str] = list(self.bundle.get("features", [
            "heart_rate", "blood_pressure", "oxygen_saturation", "respiratory_rate", "temperature"
        ]))
        self.scaler = self.bundle["scaler"]
        self.kmeans = self.bundle["kmeans"]
        self.iso = self.bundle["isolation_forest"]
        self.cluster_name_map = {int(k): str(v) for k, v in self.bundle.get("cluster_name_map", {}).items()}
        self.k = int(self.bundle.get("k", getattr(self.kmeans, "n_clusters", 3)))
        self.silhouette_score = float(self.bundle.get("silhouette_score", 0.0))
        self.project_name = str(self.bundle.get("project_name", "Robot sàng lọc sinh hiệu"))
        self.cleaning_rules = self.bundle.get("cleaning_rules", {})
        self.abnormal_rules = self.bundle.get("abnormal_rules", {})

    def _normalize_temperature(self, temp: float) -> Tuple[float, str | None]:
        # Dataset had Fahrenheit-like values; convert automatically.
        if temp > 60:
            c = (temp - 32) * 5 / 9
            return round(float(c), 2), "Nhiệt độ > 60 nên đã tự đổi từ Fahrenheit sang Celsius."
        return float(temp), None

    def _validate_physical_range(self, x: Dict[str, float]) -> List[str]:
        issues = []
        ranges = {
            "heart_rate": (30, 220, "Nhịp tim ngoài khoảng xử lý 30–220 bpm."),
            "blood_pressure": (50, 260, "Huyết áp ngoài khoảng xử lý 50–260 mmHg."),
            "oxygen_saturation": (50, 100, "SpO₂ ngoài khoảng xử lý 50–100%."),
            "respiratory_rate": (4, 80, "Nhịp thở ngoài khoảng xử lý 4–80 lần/phút."),
            "temperature": (30, 43, "Nhiệt độ ngoài khoảng xử lý 30–43°C."),
        }
        for f, (lo, hi, msg) in ranges.items():
            if x[f] < lo or x[f] > hi:
                issues.append(msg)
        return issues

    def _abnormal_reasons(self, x: Dict[str, float]) -> List[str]:
        reasons = []
        if x["heart_rate"] < 60:
            reasons.append("Nhịp tim thấp hơn ngưỡng tham chiếu (<60 bpm).")
        elif x["heart_rate"] > 100:
            reasons.append("Nhịp tim cao hơn ngưỡng tham chiếu (>100 bpm).")

        if x["blood_pressure"] < 90:
            reasons.append("Huyết áp thấp hơn ngưỡng tham chiếu (<90 mmHg).")
        elif x["blood_pressure"] >= 140:
            reasons.append("Huyết áp cao hơn ngưỡng tham chiếu (≥140 mmHg).")

        if x["oxygen_saturation"] < 95:
            reasons.append("SpO₂ thấp hơn ngưỡng tham chiếu (<95%).")

        if x["respiratory_rate"] < 12:
            reasons.append("Nhịp thở thấp hơn ngưỡng tham chiếu (<12 lần/phút).")
        elif x["respiratory_rate"] > 25:
            reasons.append("Nhịp thở cao hơn ngưỡng tham chiếu (>25 lần/phút).")

        if x["temperature"] < 36:
            reasons.append("Thân nhiệt thấp hơn ngưỡng tham chiếu (<36°C).")
        elif x["temperature"] >= 38:
            reasons.append("Thân nhiệt cao hơn ngưỡng tham chiếu (≥38°C).")
        return reasons

    def predict(self, payload: Dict[str, Any]) -> ScreeningOutput:
        missing = [f for f in self.features if payload.get(f) in (None, "")]
        if missing:
            return ScreeningOutput(
                valid=False,
                message="Thiếu thông tin: " + ", ".join(missing),
                features={},
                robot_mood="neutral",
            )

        x: Dict[str, float] = {}
        notes = []
        try:
            for f in self.features:
                x[f] = float(payload[f])
            x["temperature"], temp_note = self._normalize_temperature(x["temperature"])
            if temp_note:
                notes.append(temp_note)
        except Exception:
            return ScreeningOutput(
                valid=False,
                message="Dữ liệu nhập phải là số.",
                features={},
                robot_mood="neutral",
            )

        range_issues = self._validate_physical_range(x)
        if range_issues:
            return ScreeningOutput(
                valid=False,
                message="Dữ liệu có khả năng là lỗi cảm biến/nhập liệu. Vui lòng đo lại trước khi sàng lọc.",
                features=x,
                abnormal_reasons=range_issues,
                robot_mood="alert",
                model_info=self.info(),
            )

        arr = np.array([[x[f] for f in self.features]], dtype=float)
        # Model was trained with feature names, but the UI sends one row.
        # Suppress sklearn feature-name warnings because feature order is enforced by self.features.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scaled = self.scaler.transform(arr)
            cluster = int(self.kmeans.predict(scaled)[0])
            iso_pred = int(self.iso.predict(scaled)[0])

        cluster_label = self.cluster_name_map.get(cluster, f"Cluster {cluster}")
        anomaly = iso_pred == -1
        reasons = self._abnormal_reasons(x)
        abnormal_count = len(reasons)
        # Simple transparent score for UI explanation; model cluster remains K-Means output.
        risk_score = round(abnormal_count + (1.5 if anomaly else 0.0), 2)

        if anomaly:
            result = "Ca bất thường - ưu tiên sàng lọc"
            mood = "alert"
        elif cluster_label == "Nguy cơ cao":
            result = "Nguy cơ cao - cần kiểm tra"
            mood = "alert"
        elif cluster_label == "Cần theo dõi":
            result = "Cần theo dõi thêm"
            mood = "concerned"
        else:
            result = "Ổn định"
            mood = "happy"

        msg = "Kết quả sàng lọc sơ bộ đã sẵn sàng. " + " ".join(notes)
        return ScreeningOutput(
            valid=True,
            message=msg.strip(),
            features=x,
            cluster=cluster,
            cluster_label=cluster_label,
            anomaly=anomaly,
            abnormal_count=abnormal_count,
            abnormal_reasons=reasons,
            risk_score=risk_score,
            screening_result=result,
            robot_mood=mood,
            model_info=self.info(),
        )

    def info(self) -> Dict[str, Any]:
        return {
            "project_name": self.project_name,
            "model_type": self.bundle.get("model_type", "Unsupervised Learning"),
            "features": self.features,
            "k": self.k,
            "silhouette_score": round(self.silhouette_score, 4),
            "cluster_name_map": self.cluster_name_map,
            "cleaning_rules": self.cleaning_rules,
            "abnormal_rules": self.abnormal_rules,
        }

