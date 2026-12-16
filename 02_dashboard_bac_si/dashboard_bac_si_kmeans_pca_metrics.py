# =============================================================
#  🤖 ROBOT HỖ TRỢ SÀNG LỌC NGƯỜI CÓ CHỈ SỐ SINH HIỆU BẤT THƯỜNG
#     VÀ PHÂN NHÓM MỨC NGUY CƠ – KMeans Clustering
#  Dataset : CVD_Vital_Signs_Result.xlsx
#  ML      : Không giám sát | KMeans | Train 80% / Test 20%
#  Đánh giá: Silhouette Score | Davies-Bouldin | Calinski-Harabasz
#  v2.0    : Thêm chọn K thủ công / tự động, PCA 2D/3D, giao diện y tế
# =============================================================

import os, sys, warnings, threading
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# ── BẢNG MÀU Y TẾ SÁNG ────────────────────────────────────────
C = {
    "bg":        "#F0F6FF",
    "panel":     "#FFFFFF",
    "header":    "#0D5FA6",
    "header2":   "#1976D2",
    "accent":    "#1565C0",
    "accent2":   "#0D47A1",
    "teal":      "#00796B",
    "green":     "#2E7D32",
    "yellow":    "#F57F17",
    "orange":    "#E65100",
    "red":       "#B71C1C",
    "text":      "#1A237E",
    "text2":     "#37474F",
    "border":    "#BBDEFB",
    "grid":      "#E3F2FD",
    "chart_bg":  "#FAFCFF",
    "sidebar_sec": "#EBF3FB",
    "card_blue":   "#E3F2FD",
    "card_green":  "#E8F5E9",
    "card_red":    "#FFEBEE",
    "divider":     "#CFE2F3",
}

CLUSTER_META = {
    0: ("Ổn định",            "🟢", C["green"]),
    1: ("Cần theo dõi",       "🔵", C["header2"]),
    2: ("Nguy cơ trung bình", "🟡", C["yellow"]),
    3: ("Nguy cơ cao",        "🟠", C["orange"]),
    4: ("Nguy cơ rất cao",    "🔴", C["red"]),
}
CLUSTER_COLORS = [m[2] for m in CLUSTER_META.values()]

# ── 1. ĐỌC FILE ───────────────────────────────────────────────
_search = [
    "CVD_Vital_Signs_Result.xlsx",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "CVD_Vital_Signs_Result.xlsx"),
    os.path.join(os.path.expanduser("~"), "Downloads", "CVD_Vital_Signs_Result.xlsx"),
]
FILE = next((p for p in _search if os.path.exists(p)), _search[0])

print("=" * 65)
print("   🤖 Robot hỗ trợ sàng lọc người có chỉ số sinh hiệu bất thường")
print("      và phân nhóm mức nguy cơ – KMeans Clustering v2.0")
print("=" * 65)
print(f"\n📂 Đọc file: {FILE}")

df_raw = pd.read_excel(FILE)
print(f"   Dataset gốc: {df_raw.shape[0]:,} hàng × {df_raw.shape[1]} cột")

# ── 2. LỌC CỘT ────────────────────────────────────────────────
ALWAYS_DROP = [
    "subject_id", "icustay_id", "label",
    "cluster", "cluster_label", "screening_result",
    "isolation_result", "anomaly",
    "abn_heart_rate", "abn_blood_pressure",
    "abn_oxygen_saturation", "abn_respiratory_rate",
    "abn_temperature", "abnormal_count", "risk_score",
    "PCA1", "PCA2", "PCA3_1", "PCA3_2", "PCA3_3",
]
text_cols = df_raw.select_dtypes(include="object").columns.tolist()
drop_cols = list(set(ALWAYS_DROP + text_cols) & set(df_raw.columns))
df = df_raw.drop(columns=drop_cols)

VIET = {
    "heart_rate":        "Nhịp tim (l/phút)",
    "blood_pressure":    "Huyết áp (mmHg)",
    "oxygen_saturation": "SpO2 (%)",
    "respiratory_rate":  "Nhịp thở (l/phút)",
    "temperature":       "Nhiệt độ (°C)",
}
df.rename(columns=VIET, inplace=True)
FEATURES = list(df.columns)

# ── 3. LÀM SẠCH DỮ LIỆU ──────────────────────────────────────
n0 = len(df)
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
BOUNDS = {
    "Nhịp tim (l/phút)":  (20, 300),
    "Huyết áp (mmHg)":    (30, 300),
    "SpO2 (%)":           (50, 100),
    "Nhịp thở (l/phút)": (4,  80),
    "Nhiệt độ (°C)":      (30, 45),
}
mask = pd.Series(True, index=df.index)
for col, (lo, hi) in BOUNDS.items():
    if col in df.columns:
        mask &= df[col].between(lo, hi)
df = df[mask].reset_index(drop=True)
print(f"   Làm sạch: {n0:,} → {len(df):,} hàng")

# ── 4. CHIA TRAIN / TEST ──────────────────────────────────────
X = df[FEATURES].copy()
X_train, X_test = train_test_split(X, test_size=0.20, random_state=42)

# ── 5. CHUẨN HÓA ─────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 6. ELBOW – tính sẵn cho k=2..10 ──────────────────────────
K_RANGE  = range(2, 11)
inertias, sil_list = [], []
for k in K_RANGE:
    km  = KMeans(n_clusters=k, random_state=42, n_init=10)
    lbl = km.fit_predict(X_train_sc)
    inertias.append(km.inertia_)
    sil_list.append(silhouette_score(X_train_sc, lbl, sample_size=4000, random_state=42))

K_AUTO = int(np.argmax(sil_list)) + 2   # k tốt nhất theo Silhouette

# ── HÀM HUẤN LUYỆN KMEANS VỚI K TÙY CHỌN ─────────────────────
def run_kmeans(k):
    kmeans_ = KMeans(n_clusters=k, random_state=42, n_init=15, max_iter=500)
    train_raw_ = kmeans_.fit_predict(X_train_sc)
    test_raw_  = kmeans_.predict(X_test_sc)

    X_tr_tmp = X_train.copy(); X_tr_tmp["_cl"] = train_raw_
    risk_score_ = X_tr_tmp.groupby("_cl")[FEATURES].mean().apply(
        lambda r: r["Nhịp tim (l/phút)"] * 0.35
                + r["Huyết áp (mmHg)"]   * 0.35
                + r["Nhịp thở (l/phút)"] * 0.30, axis=1
    )
    rank_map_ = {old: new for new, old in enumerate(risk_score_.sort_values().index)}
    train_cl_ = np.array([rank_map_[c] for c in train_raw_])
    test_cl_  = np.array([rank_map_[c] for c in test_raw_])

    sil_tr_ = silhouette_score(X_train_sc, train_cl_, sample_size=5000, random_state=42)
    sil_te_ = silhouette_score(X_test_sc,  test_cl_,  sample_size=2000, random_state=42)
    db_tr_  = davies_bouldin_score(X_train_sc, train_cl_)
    db_te_  = davies_bouldin_score(X_test_sc,  test_cl_)
    ch_tr_  = calinski_harabasz_score(X_train_sc, train_cl_)
    ch_te_  = calinski_harabasz_score(X_test_sc,  test_cl_)

    # PCA 2D
    pca2_ = PCA(n_components=2, random_state=42)
    Xtr_pca2_ = pca2_.fit_transform(X_train_sc)
    Xte_pca2_ = pca2_.transform(X_test_sc)
    var2_ = pca2_.explained_variance_ratio_
    centers_pca2_ = pca2_.transform(scaler.transform(
        pd.DataFrame(kmeans_.cluster_centers_, columns=FEATURES)))
    centers_pca2_ranked_ = np.array([centers_pca2_[old] for old in risk_score_.sort_values().index])

    # PCA 3D
    pca3_ = PCA(n_components=3, random_state=42)
    Xtr_pca3_ = pca3_.fit_transform(X_train_sc)
    Xte_pca3_ = pca3_.transform(X_test_sc)
    var3_ = pca3_.explained_variance_ratio_

    return {
        "kmeans": kmeans_, "k": k,
        "train_cl": train_cl_, "test_cl": test_cl_,
        "sil_tr": sil_tr_, "sil_te": sil_te_,
        "db_tr": db_tr_, "db_te": db_te_,
        "ch_tr": ch_tr_, "ch_te": ch_te_,
        "Xtr_pca2": Xtr_pca2_, "Xte_pca2": Xte_pca2_,
        "centers_pca2": centers_pca2_ranked_, "var2": var2_,
        "Xtr_pca3": Xtr_pca3_, "Xte_pca3": Xte_pca3_, "var3": var3_,
    }

# Huấn luyện mặc định k=5 (domain)
K_OPT = 5
state = run_kmeans(K_OPT)

# Lưu kết quả
res_train = X_train.copy()
res_train["Nhóm nguy cơ"] = state["train_cl"]
res_train["Tên nhóm"]     = [CLUSTER_META[min(c, 4)][0] for c in state["train_cl"]]
res_train.to_csv("ket_qua_phan_nhom.csv", index=False, encoding="utf-8-sig")
print("💾 Đã lưu: ket_qua_phan_nhom.csv")

# =============================================================
#   GUI TKINTER – GIAO DIỆN Y TẾ SÁNG v2.1 (sidebar cuộn)
# =============================================================
root = tk.Tk()
root.title("🤖 Robot Hỗ Trợ Sàng Lọc Sinh Hiệu Bất Thường & Phân Nhóm Nguy Cơ")
root.state("zoomed")          # Mở tối đa cửa sổ
root.configure(bg=C["bg"])
root.resizable(True, True)

pca_mode_var = tk.StringVar(value="2D")
k_mode_var   = tk.StringVar(value="manual")
k_manual_var = tk.StringVar(value="5")
status_var   = tk.StringVar(value="✅ Sẵn sàng")

# ── HEADER Y TẾ ───────────────────────────────────────────────
hdr = tk.Frame(root, bg=C["header"])
hdr.pack(fill="x")
tk.Label(hdr,
         text="🏥  ROBOT HỖ TRỢ SÀNG LỌC NGƯỜI CÓ CHỈ SỐ SINH HIỆU BẤT THƯỜNG  VÀ PHÂN NHÓM MỨC NGUY CƠ",
         font=("Segoe UI", 15, "bold"), bg=C["header"], fg="white").pack(pady=(8, 2))
tk.Label(hdr,
         text="Machine Learning Không Giám Sát  •  KMeans Clustering  •  Train 80% / Test 20%",
         font=("Segoe UI", 9), bg=C["header"], fg="#90CAF9").pack(pady=(0, 7))
tk.Frame(root, bg="#00897B", height=4).pack(fill="x")

# ── STATS BAR ────────────────────────────────────────────────
sbar_outer = tk.Frame(root, bg=C["bg"], pady=5)
sbar_outer.pack(fill="x", padx=10)

def make_stat_card(parent, label, value, card_color=None, val_color=None):
    cc = card_color or C["panel"]
    vc = val_color  or C["accent2"]
    card = tk.Frame(parent, bg=cc, relief="solid", bd=1, padx=10, pady=4)
    card.pack(side="left", padx=3)
    tk.Label(card, text=label, font=("Segoe UI", 7),  bg=cc, fg=C["text2"]).pack()
    lbl = tk.Label(card, text=value, font=("Segoe UI", 11, "bold"), bg=cc, fg=vc)
    lbl.pack()
    return card, lbl

stat_configs = [
    ("🏥 Bệnh nhân",  f"{len(df):,}",              C["card_blue"],  C["accent2"]),
    ("📊 Features",    str(len(FEATURES)),           C["card_blue"],  C["teal"]),
    ("🔢 Số nhóm (k)", str(K_OPT),                  C["card_green"], C["green"]),
    ("📈 Sil. Train",  f"{state['sil_tr']:.4f}",    C["card_blue"],  C["accent2"]),
    ("📈 Sil. Test",   f"{state['sil_te']:.4f}",    C["card_blue"],  C["accent2"]),
    ("📉 DB Train",    f"{state['db_tr']:.4f}",      C["card_blue"],  C["teal"]),
    ("📉 DB Test",     f"{state['db_te']:.4f}",      C["card_blue"],  C["teal"]),
    ("📊 CH Train",    f"{state['ch_tr']:,.0f}",     C["card_blue"],  C["accent"]),
    ("🧠 PCA 2D Var",  f"{sum(state['var2']):.2%}",  C["card_green"], C["green"]),
]
stat_labels = {}
for lbl, val, cc, vc in stat_configs:
    _, lv = make_stat_card(sbar_outer, lbl, val, cc, vc)
    stat_labels[lbl] = lv

tk.Frame(root, bg=C["divider"], height=2).pack(fill="x")

# ── LAYOUT CHÍNH ──────────────────────────────────────────────
main = tk.Frame(root, bg=C["bg"])
main.pack(fill="both", expand=True, padx=6, pady=(4, 0))

# =============================================================
#  SIDEBAR – Canvas + Scrollbar → cuộn được
# =============================================================
SIDEBAR_W = 252

side_outer = tk.Frame(main, bg=C["panel"], width=SIDEBAR_W,
                      relief="solid", bd=1)
side_outer.pack(side="left", fill="y", padx=(0, 6))
side_outer.pack_propagate(False)

side_canvas = tk.Canvas(side_outer, bg=C["panel"], width=SIDEBAR_W - 16,
                        highlightthickness=0)
side_scroll = tk.Scrollbar(side_outer, orient="vertical",
                            command=side_canvas.yview)
side_canvas.configure(yscrollcommand=side_scroll.set)
side_scroll.pack(side="right", fill="y")
side_canvas.pack(side="left", fill="both", expand=True)

# Frame bên trong canvas – đây là nơi đặt tất cả widget sidebar
side = tk.Frame(side_canvas, bg=C["panel"], padx=10, pady=8)
side_win = side_canvas.create_window((0, 0), window=side, anchor="nw")

def _on_side_configure(e):
    side_canvas.configure(scrollregion=side_canvas.bbox("all"))
    side_canvas.itemconfig(side_win, width=side_canvas.winfo_width())

side.bind("<Configure>", _on_side_configure)
side_canvas.bind("<Configure>",
    lambda e: side_canvas.itemconfig(side_win, width=e.width))

# Cuộn bằng chuột
def _on_mousewheel(e):
    side_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
side_canvas.bind_all("<MouseWheel>", _on_mousewheel)

# ── Helper section header ─────────────────────────────────────
def section_hdr(parent, title):
    fr = tk.Frame(parent, bg=C["divider"])
    fr.pack(fill="x", pady=(8, 2))
    tk.Label(fr, text=title, font=("Segoe UI", 9, "bold"),
             bg=C["divider"], fg=C["header"], padx=6, pady=3).pack(anchor="w")

# ── Chọn K ───────────────────────────────────────────────────
section_hdr(side, "⚙️  Cài đặt số nhóm K")

k_frame = tk.Frame(side, bg=C["panel"])
k_frame.pack(fill="x", pady=2)
rb_manual = tk.Radiobutton(k_frame, text="✏️  Nhập thủ công",
                            variable=k_mode_var, value="manual",
                            font=("Segoe UI", 9), bg=C["panel"], fg=C["text"],
                            activebackground=C["panel"], selectcolor=C["grid"])
rb_auto   = tk.Radiobutton(k_frame, text="🔍  Tự động (K tốt nhất)",
                            variable=k_mode_var, value="auto",
                            font=("Segoe UI", 9), bg=C["panel"], fg=C["text"],
                            activebackground=C["panel"], selectcolor=C["grid"])
rb_manual.pack(anchor="w")
rb_auto.pack(anchor="w")

k_input_frame = tk.Frame(side, bg=C["grid"], pady=4, padx=8)
k_input_frame.pack(fill="x", pady=2)
tk.Label(k_input_frame, text="Nhập K (2–10):", font=("Segoe UI", 9),
         bg=C["grid"], fg=C["text"]).pack(side="left")
k_entry = tk.Entry(k_input_frame, textvariable=k_manual_var, width=4,
                   font=("Segoe UI", 10, "bold"), justify="center",
                   relief="solid", bd=1)
k_entry.pack(side="left", padx=6)

tk.Label(side, text=f"  🔍 K tối ưu gợi ý: {K_AUTO}  (Silhouette)",
         font=("Segoe UI", 8, "italic"), bg=C["panel"], fg=C["teal"]
         ).pack(anchor="w")

progress_var = tk.StringVar(value="")
tk.Label(side, textvariable=progress_var, font=("Segoe UI", 8, "italic"),
         bg=C["panel"], fg=C["orange"], wraplength=218, justify="left"
         ).pack(anchor="w")

def apply_k():
    mode = k_mode_var.get()
    if mode == "auto":
        k_new = K_AUTO
        progress_var.set(f"⚡ K tự động = {K_AUTO}")
    else:
        try:
            k_new = int(k_manual_var.get())
            if not (2 <= k_new <= 10):
                messagebox.showwarning("Lỗi K", "K phải trong khoảng 2–10!"); return
        except ValueError:
            messagebox.showwarning("Lỗi K", "Vui lòng nhập số nguyên 2–10!"); return

    progress_var.set(f"⏳ Đang huấn luyện k={k_new}…")
    btn_apply.config(state="disabled")
    root.update()

    def _train():
        global state, K_OPT
        state = run_kmeans(k_new)
        K_OPT = k_new
        root.after(0, _after_train)

    def _after_train():
        global CLUSTER_COLORS
        k = state["k"]
        for c in range(max(k, 5)):
            if c not in CLUSTER_META:
                CLUSTER_META[c] = (f"Nhóm {c}", "⚪", "#90A4AE")
        CLUSTER_COLORS = [CLUSTER_META[min(c, 4)][2] for c in range(k)]
        update_stat_cards()
        refresh_charts()
        refresh_sidebar_groups()
        progress_var.set(f"✅ Hoàn tất! K={k}")
        btn_apply.config(state="normal")

    threading.Thread(target=_train, daemon=True).start()

btn_apply = tk.Button(side, text="▶  ÁP DỤNG / CHẠY LẠI",
                      font=("Segoe UI", 10, "bold"), bg=C["header"], fg="white",
                      relief="flat", cursor="hand2", command=apply_k, pady=6)
btn_apply.pack(fill="x", pady=(4, 2))

# ── PCA 2D / 3D ──────────────────────────────────────────────
section_hdr(side, "📐 Chế độ PCA Scatter")
pca_fr = tk.Frame(side, bg=C["panel"])
pca_fr.pack(fill="x", pady=2)
tk.Radiobutton(pca_fr, text="📊 2D (PC1 vs PC2)", variable=pca_mode_var, value="2D",
               font=("Segoe UI", 9), bg=C["panel"], fg=C["text"],
               activebackground=C["panel"], selectcolor=C["grid"],
               command=lambda: refresh_charts()).pack(anchor="w")
tk.Radiobutton(pca_fr, text="🔮 3D (PC1 / PC2 / PC3)", variable=pca_mode_var, value="3D",
               font=("Segoe UI", 9), bg=C["panel"], fg=C["text"],
               activebackground=C["panel"], selectcolor=C["grid"],
               command=lambda: refresh_charts()).pack(anchor="w")


# ── Chỉ số sinh hiệu ─────────────────────────────────────────
section_hdr(side, "🩺 Chỉ số sinh hiệu bình thường")
VITALS = [
    ("❤️",  "Nhịp tim",   "60–100 l/phút"),
    ("🩸",  "Huyết áp",   "90–140 mmHg"),
    ("🫁",  "SpO2",       "95–100 %"),
    ("🌬", "Nhịp thở",   "12–20 l/phút"),
    ("🌡", "Nhiệt độ",   "36.1–37.5 °C"),
]
for icon, name, normal in VITALS:
    f = tk.Frame(side, bg=C["grid"], pady=2, padx=7)
    f.pack(fill="x", pady=1)
    r = tk.Frame(f, bg=C["grid"]); r.pack(fill="x")
    tk.Label(r, text=f"{icon} {name}", font=("Segoe UI", 8, "bold"),
             bg=C["grid"], fg=C["text"]).pack(side="left")
    tk.Label(r, text=normal, font=("Segoe UI", 8),
             bg=C["grid"], fg=C["teal"]).pack(side="right")

# ── Phân nhóm nguy cơ (sẽ cập nhật động) ────────────────────
section_hdr(side, "🎯 Phân nhóm nguy cơ")
group_frame = tk.Frame(side, bg=C["panel"])
group_frame.pack(fill="x")

def refresh_sidebar_groups():
    for w in group_frame.winfo_children():
        w.destroy()
    k = state["k"]
    train_cl = state["train_cl"]
    for c in range(k):
        label, icon, color = CLUSTER_META.get(c, (f"Nhóm {c}", "⚪", "#90A4AE"))
        f = tk.Frame(group_frame, bg=color, pady=2, padx=7)
        f.pack(fill="x", pady=1)
        n = (train_cl == c).sum()
        r = tk.Frame(f, bg=color); r.pack(fill="x")
        tk.Label(r, text=f"{icon} Nhóm {c}: {label}", font=("Segoe UI", 8, "bold"),
                 bg=color, fg="white").pack(side="left")
        tk.Label(r, text=f"{n:,} bn", font=("Segoe UI", 8),
                 bg=color, fg="white").pack(side="right")

refresh_sidebar_groups()

# ── Đánh giá mô hình ─────────────────────────────────────────
section_hdr(side, "📊 Đánh giá mô hình")
metric_frame = tk.Frame(side, bg=C["panel"])
metric_frame.pack(fill="x")
metric_lvs = {}

def refresh_metric_panel():
    for w in metric_frame.winfo_children():
        w.destroy()
    METRICS = [
        ("Silhouette Train", f"{state['sil_tr']:.4f}", "↑ tốt hơn khi gần 1"),
        ("Silhouette Test",  f"{state['sil_te']:.4f}", "↑ tốt hơn khi gần 1"),
        ("DB Train",         f"{state['db_tr']:.4f}",  "↓ tốt hơn khi nhỏ"),
        ("DB Test",          f"{state['db_te']:.4f}",  "↓ tốt hơn khi nhỏ"),
    ]
    for name, val, hint in METRICS:
        f = tk.Frame(metric_frame, bg=C["sidebar_sec"], pady=3, padx=7)
        f.pack(fill="x", pady=1)
        r = tk.Frame(f, bg=C["sidebar_sec"]); r.pack(fill="x")
        tk.Label(r, text=name, font=("Segoe UI", 8),  bg=C["sidebar_sec"], fg=C["text2"]).pack(side="left")
        tk.Label(r, text=val,  font=("Segoe UI", 9, "bold"), bg=C["sidebar_sec"], fg=C["accent2"]).pack(side="right")
        tk.Label(f, text=hint, font=("Segoe UI", 7, "italic"), bg=C["sidebar_sec"], fg="#78909C").pack(anchor="w")

refresh_metric_panel()

# ── Nút bấm ──────────────────────────────────────────────────
def show_result():
    s = state
    k = s["k"]
    lines = [f"🤖 KẾT QUẢ PHÂN NHÓM (k={k})\n\n"]
    lines.append("── TRAIN ──\n")
    tot = len(s["train_cl"])
    for c in range(k):
        label, icon, _ = CLUSTER_META.get(c, (f"Nhóm {c}", "⚪", "#90A4AE"))
        n = (s["train_cl"] == c).sum()
        lines.append(f"  {icon} {label}: {n:,} ({n/tot*100:.1f}%)\n")
    lines.append("\n── TEST ──\n")
    tot_t = len(s["test_cl"])
    for c in range(k):
        label, icon, _ = CLUSTER_META.get(c, (f"Nhóm {c}", "⚪", "#90A4AE"))
        n = (s["test_cl"] == c).sum()
        lines.append(f"  {icon} {label}: {n:,} ({n/tot_t*100:.1f}%)\n")
    lines.append(f"\n{'─'*42}\n")
    lines.append(f"  Silhouette Train : {s['sil_tr']:.4f}\n")
    lines.append(f"  Silhouette Test  : {s['sil_te']:.4f}\n")
    lines.append(f"  Davies-Bouldin Tr: {s['db_tr']:.4f}\n")
    lines.append(f"  Davies-Bouldin Te: {s['db_te']:.4f}\n")
    lines.append(f"  Calinski-Harab Tr: {s['ch_tr']:,.0f}\n")
    lines.append(f"  Calinski-Harab Te: {s['ch_te']:,.0f}\n")
    messagebox.showinfo("🤖 Kết quả AI", "".join(lines))

tk.Button(side, text="🤖 XEM KẾT QUẢ ĐẦY ĐỦ",
          font=("Segoe UI", 10, "bold"), bg=C["accent"], fg="white",
          relief="flat", cursor="hand2", command=show_result, pady=7
          ).pack(fill="x", pady=(8, 2))

def show_metric_explain():
    messagebox.showinfo("📊 Giải thích chỉ số", (
        "📊 GIẢI THÍCH CHỈ SỐ ĐÁNH GIÁ\n\n"
        "🔹 Silhouette Score (-1 → 1)\n"
        "   Đo mức độ điểm dữ liệu 'khớp' với cluster.\n"
        "   Gần 1 = tốt | Gần 0 = chồng lấp\n\n"
        "🔹 Davies-Bouldin Index (≥ 0)\n"
        "   Đo sự tương đồng giữa các cluster.\n"
        "   Càng nhỏ = cluster tách biệt tốt\n\n"
        "🔹 Calinski-Harabasz Score\n"
        "   Tỉ lệ phân tán giữa / trong cluster.\n"
        "   Càng lớn = cluster đặc & tách rõ"
    ))

tk.Button(side, text="📘 Giải thích chỉ số",
          font=("Segoe UI", 9), bg=C["grid"], fg=C["text"],
          relief="flat", cursor="hand2", command=show_metric_explain, pady=5
          ).pack(fill="x", pady=2)

# ── Ghi chú icon ─────────────────────────────────────────────
section_hdr(side, "📝 Ghi chú các ký hiệu")
icon_notes = [
    ("🏥", "Thông tin bệnh nhân / y tế"),
    ("📊", "Biểu đồ / thống kê"),
    ("📈", "Chỉ số tăng / tốt hơn khi lớn"),
    ("📉", "Chỉ số giảm / tốt hơn khi nhỏ"),
    ("🧠", "AI / Machine Learning / PCA"),
    ("🔢", "Số nhóm K trong KMeans"),
    ("🟢", "Nhóm ổn định, nguy cơ thấp"),
    ("🔵", "Cần theo dõi"),
    ("🟡", "Nguy cơ trung bình"),
    ("🟠", "Nguy cơ cao"),
    ("🔴", "Nguy cơ rất cao"),
    ("❤️",  "Nhịp tim"),
    ("🩸",  "Huyết áp"),
    ("🫁",  "SpO2 / Phổi"),
    ("🌡", "Nhiệt độ"),
    ("🌬", "Nhịp thở"),
    ("⭐",  "Tâm điểm cluster (centroid)"),
    ("✏️",  "Nhập K thủ công"),
    ("🔍", "Tự động tìm K tốt nhất"),
    ("📐", "Chế độ hiển thị PCA"),
]
notes_inner = tk.Frame(side, bg=C["panel"])
notes_inner.pack(fill="x")
for i, (ico, desc) in enumerate(icon_notes):
    if i % 2 == 0:
        row = tk.Frame(notes_inner, bg=C["panel"])
        row.pack(fill="x", pady=0)
    cell = tk.Frame(row, bg=C["grid"], padx=3, pady=1)
    cell.pack(side="left", fill="x", expand=True, padx=1, pady=1)
    tk.Label(cell, text=ico, font=("Segoe UI", 9), bg=C["grid"], width=2).pack(side="left")
    tk.Label(cell, text=desc, font=("Segoe UI", 6), bg=C["grid"], fg=C["text2"],
             anchor="w", wraplength=85, justify="left").pack(side="left", fill="x")

# ── CHART AREA ────────────────────────────────────────────────
chart_wrap = tk.Frame(main, bg=C["bg"])
chart_wrap.pack(side="left", fill="both", expand=True)

fig = plt.Figure(figsize=(16, 8.5), dpi=90, facecolor=C["bg"])
canvas = FigureCanvasTkAgg(fig, master=chart_wrap)
canvas.get_tk_widget().pack(fill="both", expand=True)

tb_frame = tk.Frame(chart_wrap, bg=C["panel"])
tb_frame.pack(fill="x")
tb = NavigationToolbar2Tk(canvas, tb_frame)
tb.config(background=C["panel"]); tb.update()

def ax_style(ax, title):
    ax.set_facecolor(C["chart_bg"])
    ax.set_title(title, color=C["header"], fontsize=9.5, fontweight="bold", pad=7)
    ax.tick_params(colors=C["text2"], labelsize=7.5)
    ax.xaxis.label.set_color(C["text2"])
    ax.yaxis.label.set_color(C["text2"])
    for sp in ax.spines.values():
        sp.set_edgecolor(C["border"])
    ax.grid(color=C["grid"], linewidth=0.8, alpha=0.9)

def update_stat_cards():
    s = state
    updates = {
        "🔢 Số nhóm (k)":  str(s["k"]),
        "📈 Sil. Train":   f"{s['sil_tr']:.4f}",
        "📈 Sil. Test":    f"{s['sil_te']:.4f}",
        "📉 DB Train":     f"{s['db_tr']:.4f}",
        "📉 DB Test":      f"{s['db_te']:.4f}",
        "📊 CH Train":     f"{s['ch_tr']:,.0f}",
        "🧠 PCA 2D Var":   f"{sum(s['var2']):.2%}",
    }
    for lbl, val in updates.items():
        if lbl in stat_labels:
            stat_labels[lbl].config(text=val)
    refresh_metric_panel()
    refresh_sidebar_groups()
    update_status_bar()

def update_status_bar():
    s = state
    status_var.set(
        f"✅ Sẵn sàng  •  {len(df):,} bệnh nhân  •  k={s['k']}  •  "
        f"Silhouette Tr={s['sil_tr']:.4f}  Te={s['sil_te']:.4f}  •  "
        f"DB Tr={s['db_tr']:.4f}  •  CH Tr={s['ch_tr']:,.0f}"
    )

def refresh_charts():
    s     = state
    k     = s["k"]
    mode  = pca_mode_var.get()
    train_cl = s["train_cl"]
    test_cl  = s["test_cl"]

    # Đảm bảo đủ màu
    colors = [CLUSTER_META.get(c, (f"Nhóm {c}", "⚪", "#90A4AE"))[2] for c in range(k)]

    fig.clear()
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.46, wspace=0.38,
                           left=0.05, right=0.97, top=0.93, bottom=0.08)

    # ── Chart 1 & 2: PCA Scatter (Train & Test) ──────────────
    if mode == "2D":
        ax1 = fig.add_subplot(gs[0, 0])
        for c in range(k):
            m = train_cl == c
            lbl_c, _, col_c = CLUSTER_META.get(c, (f"Nhóm {c}", "⚪", "#90A4AE"))
            ax1.scatter(s["Xtr_pca2"][m, 0], s["Xtr_pca2"][m, 1],
                        c=col_c, s=7, alpha=0.5, label=lbl_c, rasterized=True)
        ax1.scatter(s["centers_pca2"][:, 0], s["centers_pca2"][:, 1],
                    c=colors, s=220, marker="*",
                    edgecolors="#333", linewidths=0.8, zorder=6, label="⭐ Centroid")
        ax1.set_xlabel(f"PC1 ({s['var2'][0]:.1%})")
        ax1.set_ylabel(f"PC2 ({s['var2'][1]:.1%})")
        ax_style(ax1, f"📊 KMeans Train – PCA 2D (k={k})")
        ax1.legend(fontsize=6, loc="upper right", framealpha=0.85,
                   facecolor="white", edgecolor=C["border"])

        ax2 = fig.add_subplot(gs[0, 1])
        for c in range(k):
            m = test_cl == c
            _, _, col_c = CLUSTER_META.get(c, (f"Nhóm {c}", "⚪", "#90A4AE"))
            ax2.scatter(s["Xte_pca2"][m, 0], s["Xte_pca2"][m, 1],
                        c=col_c, s=7, alpha=0.5, rasterized=True)
        ax2.set_xlabel(f"PC1 ({s['var2'][0]:.1%})")
        ax2.set_ylabel(f"PC2 ({s['var2'][1]:.1%})")
        ax_style(ax2, f"🔬 KMeans Test – PCA 2D (k={k})")

    else:  # 3D
        ax1 = fig.add_subplot(gs[0, 0], projection="3d")
        for c in range(k):
            m = train_cl == c
            lbl_c, _, col_c = CLUSTER_META.get(c, (f"Nhóm {c}", "⚪", "#90A4AE"))
            ax1.scatter(s["Xtr_pca3"][m, 0], s["Xtr_pca3"][m, 1], s["Xtr_pca3"][m, 2],
                        c=col_c, s=5, alpha=0.5, label=lbl_c)
        ax1.set_xlabel("PC1", fontsize=7); ax1.set_ylabel("PC2", fontsize=7)
        ax1.set_zlabel("PC3", fontsize=7)
        ax1.set_title(f"📊 Train – PCA 3D (k={k})", color=C["header"],
                      fontsize=9.5, fontweight="bold")
        ax1.legend(fontsize=5.5, loc="upper right")
        ax1.tick_params(labelsize=6)

        ax2 = fig.add_subplot(gs[0, 1], projection="3d")
        for c in range(k):
            m = test_cl == c
            _, _, col_c = CLUSTER_META.get(c, (f"Nhóm {c}", "⚪", "#90A4AE"))
            ax2.scatter(s["Xte_pca3"][m, 0], s["Xte_pca3"][m, 1], s["Xte_pca3"][m, 2],
                        c=col_c, s=5, alpha=0.5)
        ax2.set_xlabel("PC1", fontsize=7); ax2.set_ylabel("PC2", fontsize=7)
        ax2.set_zlabel("PC3", fontsize=7)
        ax2.set_title(f"🔬 Test – PCA 3D (k={k})", color=C["header"],
                      fontsize=9.5, fontweight="bold")
        ax2.tick_params(labelsize=6)

    # ── Chart 3: Elbow + Silhouette ───────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ks  = list(K_RANGE)
    ax3.plot(ks, inertias, "o-", color=C["accent"], lw=2, ms=6,
             markerfacecolor=C["yellow"], label="Inertia")
    ax3.set_ylabel("Inertia", color=C["accent"])
    ax3.tick_params(axis="y", labelcolor=C["accent"])
    ax3b = ax3.twinx()
    ax3b.plot(ks, sil_list, "s--", color=C["green"], lw=2, ms=6,
              markerfacecolor=C["green"], label="Silhouette")
    ax3b.set_ylabel("Silhouette Score", color=C["green"])
    ax3b.tick_params(axis="y", labelcolor=C["green"])
    ax3.axvline(k, color=C["red"], lw=2, ls=":", label=f"k={k} (hiện tại)")
    ax3.axvline(K_AUTO, color=C["teal"], lw=1.5, ls="--", alpha=0.7, label=f"k={K_AUTO} (auto)")
    ax3.set_xlabel("k")
    ax_style(ax3, "📉 Elbow + Silhouette theo k")
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, fontsize=6.5,
               facecolor="white", edgecolor=C["border"])

    # ── Chart 4: AI Pipeline ──────────────────────────────────
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.set_facecolor("#F8FBFF")
    ax4.set_xlim(0, 10); ax4.set_ylim(0, 10)
    ax4.axis("off")
    ax4.set_title("🧠 Sơ đồ AI Pipeline", color=C["header"],
                  fontsize=9.5, fontweight="bold", pad=7)
    STEPS = [
        (f"📂 Dataset CVD Result",         C["accent2"]),
        ("🧹 Làm sạch & lọc ngoại lệ",    C["teal"]),
        ("✂️  Loại cột không liên quan",    "#6D4C41"),
        ("📏 Chuẩn hóa StandardScaler",    C["green"]),
        (f"🧠 PCA Giảm chiều ({mode})",     "#7B1FA2"),
        (f"🤖 KMeans Clustering (k={k})",   C["accent"]),
        ("📊 Đánh giá Silhouette / DB",     C["orange"]),
        ("🏥 Phân nhóm mức nguy cơ",        C["red"]),
    ]
    sh = 9.4 / len(STEPS)
    for i, (lbl, color) in enumerate(STEPS):
        y   = 9.6 - i * sh
        box = mpatches.FancyBboxPatch((0.5, y - 0.35), 9.0, 0.66,
              boxstyle="round,pad=0.08", facecolor=color,
              edgecolor="white", linewidth=1.0, alpha=0.92)
        ax4.add_patch(box)
        ax4.text(5, y + 0.0, lbl, ha="center", va="center",
                 fontsize=9, fontweight="bold", color="white")
        if i < len(STEPS) - 1:
            ax4.annotate("", xy=(5, y - 0.35), xytext=(5, y - 0.35 - 0.15),
                         arrowprops=dict(arrowstyle="-|>", color="#90A4AE", lw=1.4))

    # ── Chart 5: Phân bố nhóm ────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 0])
    x   = np.arange(k)
    w   = 0.38
    cnt_tr = [(train_cl == c).sum() for c in range(k)]
    cnt_te = [(test_cl  == c).sum() for c in range(k)]
    bars1 = ax5.bar(x - w/2, cnt_tr, w, color=colors, alpha=0.90,
                    edgecolor="white", lw=0.7, label="Train")
    bars2 = ax5.bar(x + w/2, cnt_te, w, color=colors, alpha=0.50,
                    edgecolor="white", lw=0.7, hatch="//", label="Test")
    ax5.set_xticks(x)
    ax5.set_xticklabels([f"N{c}" for c in range(k)])
    ax5.set_ylabel("Số bệnh nhân")
    ax_style(ax5, f"📊 Phân bố nhóm nguy cơ (Train vs Test)")
    ax5.legend(fontsize=7.5, facecolor="white", edgecolor=C["border"])
    for b in bars1:
        ax5.text(b.get_x() + b.get_width()/2, b.get_height() + 15,
                 f"{int(b.get_height()):,}", ha="center", va="bottom",
                 fontsize=6, color=C["text2"])

    # ── Chart 6: Boxplot Nhịp tim ────────────────────────────
    ax6 = fig.add_subplot(gs[1, 1])
    bp_data = [X_train[train_cl == c]["Nhịp tim (l/phút)"].values for c in range(k)]
    bp = ax6.boxplot(bp_data, patch_artist=True, notch=False,
                     medianprops=dict(color="white", lw=2),
                     whiskerprops=dict(color=C["text2"]),
                     capprops=dict(color=C["text2"]),
                     flierprops=dict(marker="o", markerfacecolor=C["text2"],
                                     markersize=2, alpha=0.3))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color); patch.set_alpha(0.85)
    ax6.set_xticklabels([f"N{c}" for c in range(k)])
    ax6.set_ylabel("Nhịp tim (l/phút)")
    ax_style(ax6, "❤️ Boxplot Nhịp tim theo nhóm")

    # ── Chart 7: Heatmap ─────────────────────────────────────
    ax7 = fig.add_subplot(gs[1, 2])
    corr    = X_train.corr()
    mask_up = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask_up, ax=ax7, cmap="Blues",
                annot=True, fmt=".2f", annot_kws={"size": 7},
                linewidths=0.5, linecolor="#BBDEFB",
                cbar_kws={"shrink": 0.75})
    ax7.set_title("🔥 Heatmap Tương quan", color=C["header"],
                  fontsize=9.5, fontweight="bold", pad=7)
    ax7.tick_params(colors=C["text2"], labelsize=7)
    ax7.set_xticklabels(ax7.get_xticklabels(), rotation=30, ha="right")
    ax7.set_yticklabels(ax7.get_yticklabels(), rotation=0)

    # ── Chart 8: Violin SpO2 ─────────────────────────────────
    ax8 = fig.add_subplot(gs[1, 3])
    v_data = [X_train[train_cl == c]["SpO2 (%)"].values for c in range(k)]
    parts  = ax8.violinplot(v_data, positions=list(range(k)),
                            showmedians=True, showextrema=True)
    for pc, color in zip(parts["bodies"], colors):
        pc.set_facecolor(color); pc.set_alpha(0.75)
    parts["cmedians"].set_color("white"); parts["cmedians"].set_linewidth(2)
    for key in ("cmins", "cmaxes", "cbars"):
        parts[key].set_color(C["text2"])
    ax8.set_xticks(range(k))
    ax8.set_xticklabels([f"N{c}" for c in range(k)])
    ax8.set_ylabel("SpO2 (%)")
    ax_style(ax8, "🫁 Violin SpO2 theo nhóm nguy cơ")

    fig.patch.set_facecolor(C["bg"])
    canvas.draw()

# Vẽ lần đầu
refresh_charts()

# ── STATUS BAR ────────────────────────────────────────────────
status_bar = tk.Frame(root, bg=C["border"], pady=5)
status_bar.pack(fill="x", side="bottom")
status_lbl = tk.Label(status_bar, textvariable=status_var,
                      font=("Segoe UI", 9), bg=C["border"], fg=C["text2"])
status_lbl.pack()
update_status_bar()

root.mainloop()
