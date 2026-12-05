"""
GIAO DIỆN ĐỒ HỌA CHO BÀI TẬP LỚN TỐI ƯU HÓA
Chạy:   streamlit run app.py      (trình duyệt tự mở trang http://localhost:8501)

Giao diện gọi lại đúng các hàm giải trong các file baiXX_*.py, nên kết quả
giống hệt khi chạy từng file trên terminal.
"""

import contextlib
import io
import os
import re
import traceback
from fractions import Fraction

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import sympy as sp

import nhap_lieu as nl
import bai01_don_hinh as b01
import bai02_don_hinh_hai_pha as b02
import bai03_ham_phat as b03
import bai06_chia_doi as b06
import bai07_lat_cat_vang as b07
import bai08_gauss_seidel as b08
import bai09_tim_kiem_truc_tiep as b09
import bai10_gradient as b10
import bai11_newton as b11
import bai12_tua_newton as b12
import bai14_frank_wolfe as b14
import bai15_rosen_murtagh_sargent as b15
import bai16_newton_rang_buoc_tuyen_tinh as b16
import bai17_ham_chan_newton as b17
import bai18_don_hinh_beale as b18

st.set_page_config(page_title="BTL Tối ưu hóa", page_icon="📐", layout="wide")


# ===========================================================================
# CÁC HÀM TIỆN ÍCH
# ===========================================================================
class LoiNhap(Exception):
    """Lỗi dữ liệu nhập: hiển thị thông báo cho người dùng."""


def chay_ghi(ham, *args, **kwargs):
    """Chạy hàm giải, thu lại toàn bộ phần in ra (các bảng, các bước lặp)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        kq = ham(*args, **kwargs)
    return kq, buf.getvalue()


def xac_dinh_n(cac_chuoi):
    """n = chỉ số lớn nhất của x xuất hiện trong các biểu thức đã nhập.
    Nếu chỉ nhập dạng hệ số thì n = số hệ số ở vế trái của dòng đầu tiên."""
    chi_so = [int(k) for s in cac_chuoi for k in re.findall(r"(?<![a-zA-Z])x_?(\d+)", s)]
    if chi_so:
        return max(chi_so)
    for s in cac_chuoi:
        s = nl.chuan_hoa(s)
        trai = re.split(r"<=|>=|=", s)[0]
        so = [p for p in re.split(r"[\s,;]+", trai.strip("()[]")) if p]
        if so:
            return len(so)
    raise LoiNhap("Chưa nhập hàm mục tiêu / ràng buộc.")


def cac_dong(text):
    return [d.strip() for d in text.splitlines() if d.strip()]


def doc_bt(chuoi, bien, ten="F(x)"):
    if not chuoi.strip():
        raise LoiNhap(f"Chưa nhập {ten}.")
    try:
        return nl.phan_tich(chuoi, bien)
    except Exception as e:
        raise LoiNhap(f"{ten}: {e}. Ví dụ đúng: 4(x1-5)^2 + (x2-6)^2")


def doc_so(chuoi, ten, dieu_kien=None, bao_loi=""):
    try:
        v = nl._so(str(chuoi), "float")
    except Exception:
        raise LoiNhap(f"{ten}: '{chuoi}' không phải là số (ví dụ: 0.5, 1/2, 1e-6).")
    if dieu_kien and not dieu_kien(v):
        raise LoiNhap(f"{ten}: {bao_loi}")
    return v


def doc_vec(chuoi, n, ten="x⁰"):
    phan = [p for p in re.split(r"[\s,;]+", chuoi.strip().strip("()[]")) if p]
    if len(phan) != n:
        raise LoiNhap(f"{ten} cần đúng {n} số (đang có {len(phan)}). Ví dụ: " + " ".join(["1"] * n))
    try:
        return np.array([nl._so(p, "float") for p in phan], dtype=float)
    except Exception:
        raise LoiNhap(f"{ten}: có thành phần không phải số.")


def doc_rb_tuyen_tinh(text, n, cac_dau=("<=", "=", ">="), kieu="frac", bo_dk_dau=True):
    """Đọc các ràng buộc tuyến tính (mỗi dòng một ràng buộc).
    Dòng x_j ≥ 0 được bỏ qua (điều kiện dấu đã mặc định)."""
    ds, thong_bao = [], []
    for i, dong in enumerate(cac_dong(text), 1):
        try:
            a, dau, b = nl.phan_tich_rang_buoc(dong, n, cac_dau, kieu)
        except Exception as e:
            raise LoiNhap(f"Ràng buộc dòng {i} «{dong}»: {e}.")
        khac_0 = [j for j in range(n) if a[j] != 0]
        if bo_dk_dau and b == 0 and len(khac_0) == 1:
            j = khac_0[0]
            if (dau == ">=" and a[j] > 0) or (dau == "<=" and a[j] < 0):
                thong_bao.append(f"Dòng {i}: x{j + 1} ≥ 0 là điều kiện dấu (đã mặc định) ⇒ bỏ qua, không tính vào m.")
                continue
            if (dau == "<=" and a[j] > 0) or (dau == ">=" and a[j] < 0):
                raise LoiNhap(f"Dòng {i}: x{j + 1} ≤ 0 là điều kiện dấu không dương, không nhập như ràng buộc. "
                              f"Hãy đổi biến x{j + 1} = −x{j + 1}' (đổi dấu mọi hệ số của x{j + 1}), "
                              f"giải xong lấy x{j + 1} = −x{j + 1}'. Biến tự do: x = x' − x''.")
        ds.append((a, dau, b))
    return ds, thong_bao


def doc_rb_phi_tuyen(text, bien):
    """Mỗi dòng 'vế trái <= vế phải' (hoặc >=) → g(x) ≤ 0."""
    ds = []
    for i, dong in enumerate(cac_dong(text), 1):
        s = nl.chuan_hoa(dong)
        m = re.match(r"^(.*?)(<=|>=)(.*)$", s)
        if not m:
            raise LoiNhap(f"Ràng buộc dòng {i} «{dong}»: thiếu dấu <= hoặc >=.")
        trai, dau, phai = m.groups()
        try:
            g = nl.phan_tich(trai, bien) - nl.phan_tich(phai, bien)
        except Exception as e:
            raise LoiNhap(f"Ràng buộc dòng {i} «{dong}»: {e}.")
        ds.append(sp.expand(-g if dau == ">=" else g))
    return ds


def tex_tuyen_tinh(a, bien):
    return sp.latex(sum(sp.nsimplify(ai) * v for ai, v in zip(a, bien)))


def tex_he(dong):
    return r"\begin{cases}" + r"\\ ".join(dong) + r"\end{cases}"


KY = {"<=": r"\le", ">=": r"\ge", "=": "="}


def hien_bai_toan_qhtt(c, rb, bien, loai, them_dau=True):
    dong = [f"{tex_tuyen_tinh(a, bien)} {KY[d]} {sp.latex(sp.nsimplify(b))}" for a, d, b in rb]
    if them_dau:
        dong.append(r"x_j \ge 0,\ j = 1..%d" % len(bien))
    st.latex(rf"f(x) = {tex_tuyen_tinh(c, bien)} \to \{loai}")
    st.latex(tex_he(dong))


def hien_log(text):
    with st.expander("📋 Lời giải chi tiết từng bước (bảng, các bước lặp)", expanded=True):
        st.code(text if text.strip() else "(không có nội dung)", language=None)
        st.download_button("⬇ Tải lời giải (.txt)", text, file_name="loi_giai.txt",
                           key=f"tai_{hash(text)}")


def ket_luan(text):
    """Lấy các dòng kết luận trong phần in ra để hiển thị nổi bật."""
    khoa = ("Kết luận", "KẾT LUẬN", "X* = (", "fmin", "fmax", "Nghiệm xấp xỉ", "Vậy PATƯ", "Stop.", "dừng sau",
            "KHÔNG có", "không có PATƯ", "không bị chặn", "Khả năng (")
    bo = ("Bước khởi tạo", "mọi u*_i = 0", "So sánh")
    dong = [d.strip() for d in text.splitlines()
            if any(t in d for t in khoa) and not any(t in d for t in bo)]
    if sum("dừng sau" in d for d in dong) > 1:          # Bài 10: một dòng cho mỗi thuật toán
        return [d for d in dong if "dừng sau" in d]
    return dong[-2:]


def hien_ket_luan(text):
    kl = ket_luan(text)
    if kl:
        st.success("**Kết quả:**  \n" + "  \n".join(kl))


# ---------------------------------------------------------------------------
# ĐỒ THỊ
# ---------------------------------------------------------------------------
def ve_1d(F, a, b, x_sao):
    xs = np.linspace(a, b, 400)
    ys = [F(x) for x in xs]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(xs, ys, label="F(x)")
    if x_sao is not None:
        ax.plot([x_sao], [F(x_sao)], "ro", label=f"x* ≈ {x_sao:.4f}")
    ax.grid(alpha=.3)
    ax.legend()
    ax.set_xlabel("x")
    cot, _ = st.columns([3, 2])
    cot.pyplot(fig)
    plt.close(fig)


def ve_2d(F=None, rang_buoc=(), diem=None, khung=None, x_khong_am=False, tieu_de=""):
    """F: hàm 2 biến (hoặc None); rang_buoc: các hàm g(x) ≤ 0 (miền chấp nhận được
    được tô màu); diem: dict tên → (x1, x2)."""
    diem = {k: v for k, v in (diem or {}).items() if v is not None}
    if khung is None:
        pts = np.array(list(diem.values())) if diem else np.zeros((1, 2))
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        r = max(hi - lo) if np.any(hi > lo) else 2.0
        r = max(r, 1.0)
        lo, hi = lo - 0.6 * r, hi + 0.6 * r
        if x_khong_am:
            lo = np.minimum(lo, -0.1 * r)
        khung = (lo[0], hi[0], lo[1], hi[1])
    x = np.linspace(khung[0], khung[1], 300)
    y = np.linspace(khung[2], khung[3], 300)
    X, Y = np.meshgrid(x, y)
    fig, ax = plt.subplots(figsize=(6, 4.6))
    if F is not None:
        with np.errstate(all="ignore"):
            Z = np.vectorize(lambda a, b: F(np.array([a, b])))(X, Y)
        Z = np.where(np.isfinite(Z), Z, np.nan)
        if np.isfinite(np.nanmin(Z)):
            muc = np.nanpercentile(Z, np.linspace(1, 95, 18))
            muc = np.unique(muc)
            if len(muc) > 1:
                cs = ax.contour(X, Y, Z, levels=muc, cmap="viridis", linewidths=.8)
                ax.clabel(cs, fontsize=7, fmt="%.3g")
    if rang_buoc or x_khong_am:
        mien = np.ones_like(X, dtype=bool)
        if x_khong_am:
            mien &= (X >= 0) & (Y >= 0)
        for g in rang_buoc:
            with np.errstate(all="ignore"):
                G = np.vectorize(lambda a, b: g(np.array([a, b])))(X, Y)
            mien &= (G <= 1e-9)
        ax.contourf(X, Y, mien.astype(float), levels=[0.5, 1.5], colors=["#4c9be8"], alpha=.25)
        ax.contour(X, Y, mien.astype(float), levels=[0.5], colors=["#1f5fa8"], linewidths=1.2)
    mau = {"x⁰": "ks", "x*": "r*"}
    for ten, p in diem.items():
        ax.plot([p[0]], [p[1]], mau.get(ten, "o"), markersize=12 if ten == "x*" else 7,
                label=f"{ten} = ({p[0]:.4g}; {p[1]:.4g})")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.grid(alpha=.3)
    if diem:
        ax.legend(loc="best", fontsize=8)
    if tieu_de:
        ax.set_title(tieu_de, fontsize=10)
    cot, _ = st.columns([3, 2])
    cot.pyplot(fig)
    plt.close(fig)


def ham_tuyen_tinh(a, d, b):
    """Ràng buộc tuyến tính → hàm g(x) ≤ 0 (dấu = được coi gần đúng bằng |·| ≤ ε)."""
    a = np.array([float(v) for v in a])
    b = float(b)
    if d == "<=":
        return lambda x: a @ x - b
    if d == ">=":
        return lambda x: b - a @ x
    return lambda x: abs(a @ x - b) - 0.02 * (1 + abs(b))


# ---------------------------------------------------------------------------
# HƯỚNG DẪN NHẬP (lấy từ HUONG_DAN_NHAP.md)
# ---------------------------------------------------------------------------
@st.cache_data
def doc_huong_dan():
    duong_dan = os.path.join(os.path.dirname(os.path.abspath(__file__)), "HUONG_DAN_NHAP.md")
    try:
        text = open(duong_dan, encoding="utf-8").read()
    except OSError:
        return {}, ""
    phan = re.split(r"\n(?=## )", text)
    chung = next((p for p in phan if p.startswith("## 0.")), "")
    theo_bai = {}
    for p in phan:
        m = re.match(r"## Bài (\d+)", p)
        if m:
            so = [int(k) for k in re.findall(r"Bài (\d+)\.", p.splitlines()[0])]
            for k in so:
                theo_bai[k] = p
    return theo_bai, chung




# ===========================================================================
# THƯ VIỆN VÍ DỤ MẪU (mỗi ví dụ kèm đáp số để đối chiếu)
# ===========================================================================
VI_DU = {
    1: [
        ("VD9 slide - dạng chuẩn, min", "fmin = −18, X* = (0; 0; 16; 4; 40; 0)",
         {"loai": "min", "f": "2x1 + 3x2 - x3 - 1/2x4",
          "rb": "x1 - x2 + x3 + 1/2x4 = 18\nx2 - 4x3 + 8x4 + x5 = 8\n-2x2 + 2x3 - 3x4 + x6 = 20", "J": ""}),
        ("Max 2 biến, toàn ràng buộc ≤", "x* = (2; 6), fmax = 36",
         {"loai": "max", "f": "3x1 + 5x2", "rb": "x1 <= 4\n2x2 <= 12\n3x1 + 2x2 <= 18", "J": ""}),
        ("Max 3 biến, nghiệm phân số", "x* = (5/2; 3/2; 0), fmax = 21/2",
         {"loai": "max", "f": "3x1 + 2x2 + 4x3", "rb": "x1 + x2 + 2x3 <= 4\n2x1 + 3x3 <= 5\n2x1 + x2 + 3x3 <= 7", "J": ""}),
        ("Ví dụ 12 slide - cho sẵn PACB, nhập J", "X* = (3; 0; 0; 17; 10; 0; 0), fmin = 13",
         {"loai": "min", "f": "2x1 + x2 + 4x3 + x4 - x5",
          "rb": "3x1 - x2 + 2x3 + x4 - x6 = 26\n4x2 - x3 + 2x5 + x7 = 20\nx1 + 2x2 - 2x3 + x5 = 13", "J": "1 2 4"}),
        ("Ví dụ 13 slide - có =, ≥, vế phải âm; J = 2 3 6", "x* = (0; 7; 23; 0), fmin = −34",
         {"loai": "min", "f": "-4x1 + 5x2 - 3x3 + 5x4",
          "rb": "-x1 + 3x2 - x3 + x4 = -2\n3x1 - x2 + 2x3 - x4 >= 14\n2x1 + x2 + x3 - 3x4 <= 30", "J": "2 3 6"}),
        ("Hàm mục tiêu không bị chặn", "Không có PATƯ (f không bị chặn trên)",
         {"loai": "max", "f": "x1 + x2", "rb": "x1 - x2 <= 1\n-x1 + x2 <= 2", "J": ""}),
    ],
    2: [
        ("Ví dụ 15 slide", "X* = (3; 2; 5; 0), fmin = 8",
         {"loai": "min", "f": "-3x1 + x2 + 3x3 - x4",
          "rb": "x1 + 2x2 - x3 + x4 = 2\n2x1 - 6x2 + 3x3 + 3x4 = 9\nx1 - x2 + x3 - x4 = 6"}),
        ("Bài toán khẩu phần ăn (ràng buộc ≥)", "x* = (10; 0; 0; 0), fmin = 120",
         {"loai": "min", "f": "12x1 + 9x2 + 7x3 + 8x4",
          "rb": "3x1 + 2x2 + x3 + 2x4 >= 28\n2x1 + x2 + x3 + 2x4 >= 20\n4x1 + 3x2 + 2x3 + x4 >= 40"}),
        ("Bài toán vô nghiệm (P* > 0)", "Bài toán ban đầu KHÔNG có phương án",
         {"loai": "min", "f": "x1 + x2", "rb": "x1 + x2 = 1\nx1 + x2 = 3"}),
    ],
    3: [
        ("Thí dụ 2.4 slide", "x* = (14; 0; 17; 5), F* = 4",
         {"loai": "min", "f": "-3x1 + x2 + 3x3 - x4", "rb": "x1 + 2x2 - x3 + x4 = 2\n2x1 - x3 - x4 = 6\nx1 - x2 - x4 = 9"}),
        ("Ví dụ 15 slide (so với hai pha)", "X* = (3; 2; 5; 0), fmin = 8",
         {"loai": "min", "f": "-3x1 + x2 + 3x3 - x4",
          "rb": "x1 + 2x2 - x3 + x4 = 2\n2x1 - 6x2 + 3x3 + 3x4 = 9\nx1 - x2 + x3 - x4 = 6"}),
        ("Max có ràng buộc ≥", "x* = (4; 6), fmax = 42",
         {"loai": "max", "f": "3x1 + 5x2", "rb": "x1 <= 4\n2x2 <= 12\n3x1 + 2x2 >= 18"}),
    ],
    6: [
        ("Ví dụ slide: x³ − 2x² trên [−1; 1]", "x* ≈ −1, F* ≈ −3", {"F": "x^3 - 2x^2", "a": "-1", "b": "1", "e": "1e-3"}),
        ("x⁴ − 14x³ + 60x² − 70x trên [0; 2]", "x* ≈ 0.7809, F* ≈ −24.3696",
         {"F": "x^4 - 14x^3 + 60x^2 - 70x", "a": "0", "b": "2", "e": "1e-4"}),
        ("x² − sin(x) trên [0; 2]", "x* ≈ 0.4502, F* ≈ −0.2325", {"F": "x^2 - sin(x)", "a": "0", "b": "2", "e": "1e-5"}),
    ],
    8: [
        ("Ví dụ slide: 4(x1−5)² + (x2−6)²", "x* = (5; 6), F* = 0", {"F": "4(x1-5)^2 + (x2-6)^2", "x0": "8 9", "e": "1e-6"}),
        ("Hàm 3 biến có số hạng chéo", "x* ≈ (2.0833; −0.1667; 1.4167)",
         {"F": "x1^2 + 2x2^2 + x3^2 + x1x2 - x2x3 - 4x1 - 3x3", "x0": "0 0 0", "e": "1e-6"}),
    ],
    9: [
        ("Ví dụ slide: (x1−5)² + (x2−6)², δ = 0.5", "x* = (5; 6), F* = 0",
         {"F": "(x1-5)^2 + (x2-6)^2", "x0": "8 9", "e": "1e-3", "d": "0.5"}),
        ("(x1−2)⁴ + (x1−2x2)²", "x* ≈ (2; 1), F* ≈ 0", {"F": "(x1-2)^4 + (x1-2x2)^2", "x0": "0 3", "e": "1e-3", "d": "0.5"}),
    ],
    10: [
        ("Ví dụ slide (quán tính): 2x1² + x2² + x1x2 − x1 − x2", "x* = (1/7; 3/7) ≈ (0.142857; 0.428571), F* = −2/7",
         {"F": "2x1^2 + x2^2 + x1x2 - x1 - x2", "x0": "1 1", "e": "1e-6"}),
        ("Ví dụ slide (gradient): (x1−5)² + 4(x2−6)²", "x* = (5; 6), F* = 0",
         {"F": "(x1-5)^2 + 4(x2-6)^2", "x0": "8 9", "e": "1e-6"}),
    ],
    11: [
        ("Hàm Rosenbrock", "x* = (1; 1), F* = 0 (6 bước)", {"F": "100(x2 - x1^2)^2 + (1 - x1)^2", "x0": "-1.2 1", "e": "1e-8"}),
        ("Ví dụ slide: (x1−5)² + 4(x2−6)²", "x* = (5; 6) sau 1 bước", {"F": "(x1-5)^2 + 4(x2-6)^2", "x0": "8 9", "e": "1e-8"}),
    ],
    12: [
        ("Ví dụ slide: A = diag(1,5,25), b = (−1,−1,−1)", "x* = (−1; −0.2; −0.04), f* = −0.62",
         {"F": "1/2(x1^2 + 5x2^2 + 25x3^2) + x1 + x2 + x3", "x0": "0 0 0", "e": "1e-6"}),
        ("Hàm Rosenbrock", "x* ≈ (1; 1), f* ≈ 0", {"F": "100(x2 - x1^2)^2 + (1 - x1)^2", "x0": "-1.2 1", "e": "1e-6"}),
    ],
    14: [
        ("Ví dụ 4.1 slide", "x* = (0; 1), F* = −70",
         {"F": "8x1^2 + 10x2^2 + 12x1x2 + 50x1 - 80x2", "rb": "x1 + x2 <= 1\nx1 <= 1/2", "x1": "0 0"}),
        ("Ví dụ 4.2 slide (dạng chính tắc, 6 biến)", "x* = (0; 0; 4; ...), f* = −56",
         {"F": "x1^2 + 2x2^2 + 3x3^2 - x1x2 - 2x1x3 - x2x3 + 10x1 + 9x2 - 26x3",
          "rb": "x1 + x2 + x3 + x4 = 4\nx1 + 2x2 + x3 - x5 = 3\n2x1 + 2x2 + x3 - x5 + x6 = 4", "x1": ""}),
        ("(x1−2)² + (x2−2)², x1 + x2 ≤ 2", "x* = (1; 1), F* = 2",
         {"F": "(x1-2)^2 + (x2-2)^2", "rb": "x1 + x2 <= 2", "x1": ""}),
    ],
    15: [
        ("Ví dụ 4.3 slide", "x* = (0; 1), F* = −70",
         {"F": "8x1^2 + 10x2^2 + 12x1x2 + 50x1 - 80x2", "g": "8x1^2 + x2^2 <= 2", "q": "x1 + x2 <= 1\nx1 <= 1/2", "x0": "0 0"}),
    ],
    16: [
        ("Đường trung tâm −Σ log xᵢ, n = 4", "x* = (0.25; 0.25; 0.25; 0.25), f* = 4·log 4 ≈ 5.5452",
         {"F": "-log(x1) - log(x2) - log(x3) - log(x4)", "rb": "x1 + x2 + x3 + x4 = 1",
          "xa": "0.1 0.2 0.3 0.4", "xb": "1 2 3 4"}),
        ("Hàm bậc hai, 2 ràng buộc đẳng thức", "x* ≈ (1.6471; 0.6471; 0.7059), f* ≈ 3.8824",
         {"F": "x1^2 + 2x2^2 + 3x3^2 - x1x3", "rb": "x1 + x2 + x3 = 3\nx1 - x2 = 1", "xa": "2 1 0", "xb": "0 0 0"}),
    ],
    17: [
        ("Ví dụ 4.3 bằng hàm chắn", "x* ≈ (0; 1), f* ≈ −70",
         {"F": "8x1^2 + 10x2^2 + 12x1x2 + 50x1 - 80x2", "g": "x1 + x2 <= 1\n8x1^2 + x2^2 <= 2\nx1 >= 0\nx2 >= 0",
          "eq": "", "x0": "0.1 0.1", "tau": "1", "l": "10", "e": "1e-6"}),
        ("Có ràng buộc đẳng thức, tự tìm x⁰", "x* ≈ (0.9; 0; 0.1), f* ≈ 12.42",
         {"F": "(x1-1)^2 + (x2-2)^2 + (x3-3)^2", "g": "x1 >= 0\nx2 >= 0\nx3 >= 0",
          "eq": "x1 + x2 + x3 = 1\nx1 - x2 = 0.9", "x0": "", "tau": "1", "l": "10", "e": "1e-6"}),
    ],
    18: [
        ("Ví dụ 1 slide", "x* = (2; 4), F* = −224",
         {"F": "20x1^2 + 5x2^2 - 18x1x2 - 20x1 - 50x2", "rb": "x1 + x2 <= 6\nx1 + 4x2 <= 18"}),
        ("Nghiệm nằm trong miền (có biến tự do)", "x* = (1; 2), F* = −5",
         {"F": "x1^2 + x2^2 - 2x1 - 4x2", "rb": "x1 + x2 <= 4"}),
    ],
}
VI_DU[7] = VI_DU[6]


def nap_vi_du(k, du_lieu):
    """Callback: chép dữ liệu ví dụ vào các ô nhập (chạy trước khi vẽ lại trang)."""
    for ten, gia_tri in du_lieu.items():
        st.session_state[f"{k}_{ten}"] = gia_tri


def xoa_trang(k, cac_o):
    for ten in cac_o:
        st.session_state[f"{k}_{ten}"] = ""


def chon_vi_du(k, bai, cac_o_xoa):
    """Khung chọn ví dụ mẫu: ví dụ đầu tiên được nạp sẵn khi mở bài lần đầu."""
    ds = VI_DU[bai]
    if f"{k}_da_khoi_tao" not in st.session_state:
        nap_vi_du(k, ds[0][2])
        st.session_state[f"{k}_da_khoi_tao"] = True
    with st.container(border=True):
        c1, c2, c3 = st.columns([5, 1.3, 1.3])
        i = c1.selectbox("📚 Ví dụ mẫu (chọn rồi bấm Nạp)", range(len(ds)), format_func=lambda j: ds[j][0],
                         key=f"{k}_vd")
        c2.write("")
        c2.button("Nạp ví dụ", key=f"{k}_nap", on_click=nap_vi_du, args=(k, ds[i][2]), use_container_width=True)
        c3.write("")
        c3.button("Xóa trắng", key=f"{k}_xoa", on_click=xoa_trang, args=(k, cac_o_xoa), use_container_width=True,
                  help="Xóa các ô để tự nhập bài toán của bạn")
        dap_so = ds[i][1].replace("*", "\\*")
        st.caption(f"🎯 Đáp số của ví dụ đang chọn: **{dap_so}** — giải xong hãy so với khung Kết quả.")


# ===========================================================================
# KIỂM TRA DỮ LIỆU TRỰC TIẾP
# ===========================================================================
class KiemTra:
    """Danh sách kết quả kiểm tra từng ô nhập: (mức, tên, nội dung).
    mức: 'ok' ✅, 'canh_bao' ⚠️ (vẫn giải được), 'loi' ❌ (phải sửa)."""

    BIEU_TUONG = {"ok": "✅", "canh_bao": "⚠️", "loi": "❌"}

    def __init__(self):
        self.ds = []

    def them(self, muc, ten, noi_dung):
        self.ds.append((muc, ten, noi_dung))

    @property
    def dat(self):
        return all(m != "loi" for m, _, _ in self.ds)

    def hien(self):
        so_loi = sum(m == "loi" for m, _, _ in self.ds)
        tieu_de = "🔍 Kiểm tra dữ liệu — " + ("tất cả hợp lệ, có thể bấm Giải" if so_loi == 0
                                            else f"còn {so_loi} lỗi cần sửa")
        with st.container(border=True):
            (st.success if so_loi == 0 else st.error)(tieu_de)
            for muc, ten, nd in self.ds:
                st.markdown(f"{self.BIEU_TUONG[muc]} **{ten}:** {nd}")


def tex(bt):
    return f"${sp.latex(bt)}$"


def kt_bt(kt, chuoi, bien, ten):
    """Kiểm tra một biểu thức hàm; trả về biểu thức sympy hoặc None."""
    if not chuoi.strip():
        kt.them("loi", ten, "chưa nhập. Ví dụ: `4(x1-5)^2 + (x2-6)^2`")
        return None
    try:
        bt = nl.phan_tich(chuoi, bien)
    except Exception as e:
        kt.them("loi", ten, f"{e}. Ví dụ đúng: `4(x1-5)^2 + (x2-6)^2`, `2x1x2`, `log(x1)`")
        return None
    kt.them("ok", ten, f"chương trình đọc được {ten} = {tex(bt)}")
    return bt


def kt_so(kt, chuoi, ten, dieu_kien=None, bao_loi="", goi_y="0.5, 1/2, 1e-6"):
    try:
        v = nl._so(str(chuoi), "float")
    except Exception:
        kt.them("loi", ten, f"'{chuoi}' không phải số. Ví dụ: {goi_y}")
        return None
    if dieu_kien and not dieu_kien(v):
        kt.them("loi", ten, f"= {v:g} — {bao_loi}")
        return None
    kt.them("ok", ten, f"= {v:g}")
    return v


def kt_vec(kt, chuoi, n, ten, F=None, bat_buoc=True):
    """Kiểm tra vector n thành phần; nếu có F thì kiểm tra thêm F(x) xác định."""
    if not chuoi.strip():
        if bat_buoc:
            kt.them("loi", ten, f"chưa nhập ({n} số cách nhau bởi dấu cách)")
        return None
    phan = [p for p in re.split(r"[\s,;]+", chuoi.strip().strip("()[]")) if p]
    if len(phan) != n:
        kt.them("loi", ten, f"cần đúng **{n}** số vì bài toán có n = {n} biến (đang có {len(phan)}). "
                            f"Ví dụ: `{' '.join(['1'] * n)}`")
        return None
    try:
        x = np.array([nl._so(p, "float") for p in phan], dtype=float)
    except Exception:
        kt.them("loi", ten, "có thành phần không phải số")
        return None
    if F is not None and not np.isfinite(F(x)):
        kt.them("loi", ten, f"= ({'; '.join(f'{v:g}' for v in x)}) không thuộc miền xác định của hàm "
                            "(ví dụ log của số ≤ 0)")
        return None
    gt = f", F(x⁰) = {F(x):.6g}" if F is not None else ""
    kt.them("ok", ten, f"= ({'; '.join(f'{v:g}' for v in x)}){gt}")
    return x


def kt_rb_tuyen_tinh(kt, text, n, cac_dau=("<=", "=", ">="), kieu="frac", bo_dk_dau=True, ten="Ràng buộc",
                     bat_buoc=True):
    """Kiểm tra từng dòng ràng buộc tuyến tính; trả về danh sách hợp lệ."""
    bien = nl.tao_bien(n)
    ds = []
    dong = cac_dong(text)
    if not dong:
        if bat_buoc:
            kt.them("loi", ten, "chưa nhập ràng buộc nào (mỗi dòng một ràng buộc, ví dụ `x1 + x2 <= 4`)")
        return ds
    for i, d in enumerate(dong, 1):
        try:
            a, dau, b = nl.phan_tich_rang_buoc(d, n, cac_dau, kieu)
        except Exception as e:
            kt.them("loi", f"{ten} dòng {i}", f"«{d}» — {e}. Ví dụ: `x1 + 2x2 - x3 <= 6` hoặc `1 2 -1 <= 6`")
            continue
        khac_0 = [j for j in range(n) if a[j] != 0]
        if bo_dk_dau and b == 0 and len(khac_0) == 1:
            j = khac_0[0]
            if (dau == ">=" and a[j] > 0) or (dau == "<=" and a[j] < 0):
                kt.them("canh_bao", f"{ten} dòng {i}",
                        f"$x_{{{j + 1}}} \\ge 0$ là điều kiện dấu (đã mặc định) ⇒ bỏ qua, không tính vào m")
                continue
            if (dau == "<=" and a[j] > 0) or (dau == ">=" and a[j] < 0):
                kt.them("loi", f"{ten} dòng {i}",
                        f"$x_{{{j + 1}}} \\le 0$ là điều kiện dấu không dương, không nhập như ràng buộc. "
                        f"Đổi biến $x_{{{j + 1}}} = -x'_{{{j + 1}}}$: đổi dấu mọi hệ số của x{j + 1}; "
                        f"giải xong lấy $x_{{{j + 1}}} = -x'_{{{j + 1}}}$")
                continue
        kt.them("ok", f"{ten} dòng {i}",
                f"${tex_tuyen_tinh(a, bien)} {KY[dau]} {sp.latex(sp.nsimplify(b))}$")
        ds.append((a, dau, b))
    return ds


def kt_rb_phi_tuyen(kt, text, bien, ten="g", bat_buoc=True):
    ds = []
    dong = cac_dong(text)
    if not dong and bat_buoc:
        kt.them("loi", "Ràng buộc", "chưa nhập ràng buộc nào (ví dụ `8x1^2 + x2^2 <= 2`)")
    for i, d in enumerate(dong, 1):
        s = nl.chuan_hoa(d)
        m = re.match(r"^(.*?)(<=|>=)(.*)$", s)
        if not m:
            kt.them("loi", f"{ten}{i}", f"«{d}» — thiếu dấu `<=` hoặc `>=`")
            continue
        trai, dau, phai = m.groups()
        try:
            g = nl.phan_tich(trai, bien) - nl.phan_tich(phai, bien)
        except Exception as e:
            kt.them("loi", f"{ten}{i}", f"«{d}» — {e}")
            continue
        g = sp.expand(-g if dau == ">=" else g)
        kt.them("ok", f"{ten}{i}", f"${ten}_{{{i}}}(x) = {sp.latex(g)} \\le 0$")
        ds.append(g)
    return ds


def kt_n(kt, cac_chuoi):
    try:
        n = xac_dinh_n(cac_chuoi)
    except LoiNhap as e:
        kt.them("loi", "Số biến n", str(e))
        return None
    kt.them("ok", "Số biến n", f"= {n} (đếm tự động theo chỉ số lớn nhất của x đã nhập)")
    return n


def o_nhap(nhan, key, goi_y="", help=None, cao=False, chieu_cao=110):
    """Ô nhập lấy giá trị từ session_state (để nút Nạp ví dụ điền được), kèm dòng gợi ý định dạng."""
    st.session_state.setdefault(key, "")
    if cao:
        v = st.text_area(nhan, key=key, help=help, height=chieu_cao)
    else:
        v = st.text_input(nhan, key=key, help=help)
    if goi_y:
        st.caption("✏️ " + goi_y)
    return v


def nut_giai(k, kt):
    if not kt.dat:
        st.button("▶ Giải", type="primary", key=f"{k}_giai", disabled=True)
        st.caption("Nút Giải sẽ bật khi bảng kiểm tra không còn ❌.")
        return False
    return st.button("▶ Giải", type="primary", key=f"{k}_giai")


GY_HAM = "Lũy thừa `^`, nhân `*` hoặc viết liền: `4(x1-5)^2 + (x2-6)^2`, `12x1x2`, `log(x1)`, `1/2x1`"
GY_RB = ("Mỗi dòng một ràng buộc: `x1 + 2x2 - x3 <= 6` hoặc `1 2 -1 <= 6`; dấu `<=`, `>=`, `=`. "
         "KHÔNG nhập `xj >= 0`.")
GY_X0 = "n số cách nhau bởi dấu cách, ví dụ `8 9`"
GY_EPS = "Số dương nhỏ: `1e-4` … `1e-8`"


# ===========================================================================
# GIAO DIỆN TỪNG BÀI
# ===========================================================================
def ui_qhtt(k, bai):
    """Bài 1, 2, 3 - quy hoạch tuyến tính."""
    o = ["f", "rb", "J"] if bai == 1 else ["f", "rb"]
    chon_vi_du(k, bai, o)
    st.session_state.setdefault(f"{k}_loai", "min")
    trai, phai = st.columns([1, 1])
    with trai:
        loai = st.radio("Loại bài toán", ["min", "max"], horizontal=True, key=f"{k}_loai",
                        help="Xem cuối hàm mục tiêu trong đề: → min hay → max.")
        f_txt = o_nhap("Hàm mục tiêu f(x) =", f"{k}_f", "`3x1 + 5x2` hoặc dãy hệ số `3 5`")
        rb_txt = o_nhap("Các ràng buộc", f"{k}_rb", GY_RB, cao=True)
        J_txt = ""
        if bai == 1:
            J_txt = o_nhap("Cơ sở J của PACB xuất phát (để trống = tự tìm)", f"{k}_J",
                           "Trống nếu bài toán có dạng chuẩn. Đề cho PACB X⁰ ⇒ J = chỉ số các xⱼ > 0, ví dụ `1 2 4`")
    kt = KiemTra()
    kt.them("ok", "Loại", f"f(x) → **{loai}**" + (" (sẽ giải −f → min rồi đổi dấu)" if loai == "max" else ""))
    n = kt_n(kt, [f_txt] + cac_dong(rb_txt))
    c, rb, J = None, [], None
    if n:
        bien = nl.tao_bien(n)
        try:
            c = nl.he_so_tuyen_tinh(f_txt, n)
            kt.them("ok", "Hàm mục tiêu", f"$f(x) = {tex_tuyen_tinh(c, bien)} \\to \\{loai}$")
        except Exception as e:
            kt.them("loi", "Hàm mục tiêu", f"{e}. Ví dụ: `3x1 + 5x2` (phải là biểu thức tuyến tính)")
        rb = kt_rb_tuyen_tinh(kt, rb_txt, n)
        if rb:
            kt.them("ok", "Số ràng buộc m", f"= {len(rb)} (đếm tự động, không tính xⱼ ≥ 0)")
        if bai == 1 and c is not None and rb and kt.dat:
            _, A, b, _ = nl.chuyen_chinh_tac(c, rb, in_ra=False)
            for i in range(len(b)):
                if b[i] < 0:
                    A[i] = [-v for v in A[i]]
            N = len(A[0])
            if J_txt.strip():
                try:
                    J = [int(t) for t in J_txt.replace(",", " ").split()]
                    if len(J) != len(rb) or not all(1 <= j <= N for j in J):
                        raise ValueError
                    kt.them("ok", "Cơ sở J", "{" + "; ".join(map(str, J)) + "}" + f" ({len(J)} chỉ số trong 1..{N}; "
                            f"x{n + 1}..x{N} là biến bù nếu có)")
                except ValueError:
                    kt.them("loi", "Cơ sở J", f"cần đúng m = {len(rb)} số nguyên trong 1..{N}, ví dụ `1 2 4`")
            elif None in b01.tim_co_so_don_vi(A):
                kt.them("loi", "Cơ sở J", "A không có đủ m vector đơn vị (có ràng buộc = hoặc ≥) ⇒ "
                        "nhập J của PACB đã biết, hoặc dùng Bài 2 (hai pha) / Bài 3 (hàm phạt)")
            else:
                kt.them("ok", "Cơ sở J", "để trống — bài toán có dạng chuẩn, chương trình tự tìm được cơ sở")
    with phai:
        kt.hien()
    if not nut_giai(k, kt):
        return

    def giai():
        print("Bài toán đã nhập:")
        nl.in_qhtt(c, rb, loai)
        c2_, A, b, _ = nl.chuyen_chinh_tac(c, rb, loai=loai)
        for i in range(len(b)):
            if b[i] < 0:
                A[i] = [-v for v in A[i]]
                b[i] = -b[i]
                print(f"Nhân hai vế ràng buộc {i + 1} với −1 để b_{i + 1} ≥ 0.")
        print()
        if bai == 1:
            return b01.don_hinh(c2_, A, b, J=J, loai=loai)[0]
        cc = c2_ if loai == "min" else [-v for v in c2_]
        if loai == "max":
            print("Bài toán max ⇒ giải  g(x) = −f(x) → min.")
        x, fx = (b02.don_hinh_hai_pha if bai == 2 else b03.ham_phat)(cc, A, b)
        if x is not None:
            print("\nKẾT LUẬN:  x* = (" + "; ".join(nl.ps(v) for v in x[:n]) + "),  "
                  + ("fmax = " + nl.ps(-fx) if loai == "max" else "fmin = " + nl.ps(fx)))
        return x
    x, log = chay_ghi(giai)
    hien_ket_luan(log)
    if n == 2:
        cf = np.array([float(v) for v in c])
        ve_2d(lambda z: cf @ z, [ham_tuyen_tinh(a, d, b) for a, d, b in rb],
              {"x*": (float(x[0]), float(x[1])) if x is not None else None}, x_khong_am=True,
              tieu_de="Miền ràng buộc (tô màu) và các đường mức của f")
    hien_log(log)


def ui_mot_bien(k, bai):
    """Bài 6, 7 - cực tiểu hàm một biến."""
    chon_vi_du(k, bai, ["F", "a", "b", "e"])
    x = sp.Symbol("x")
    trai, phai = st.columns(2)
    with trai:
        F_txt = o_nhap("Hàm F(x) =", f"{k}_F", "Hàm MỘT biến, biến ký hiệu là `x`: `x^3 - 2x^2`, `x^2 - sin(x)`")
        a_txt = o_nhap("Đầu mút trái a", f"{k}_a", "Lấy theo đoạn [a; b] trong đề")
        b_txt = o_nhap("Đầu mút phải b", f"{k}_b", "b > a")
        e_txt = o_nhap("Sai số ε", f"{k}_e", "Dừng khi độ dài khoảng < ε. " + GY_EPS)
    kt = KiemTra()
    F_bt = kt_bt(kt, F_txt, [x], "F(x)")
    a = kt_so(kt, a_txt, "a")
    b = kt_so(kt, b_txt, "b", (lambda v: v > a) if a is not None else None, "cần b > a")
    eps = kt_so(kt, e_txt, "ε", lambda v: v > 0, "cần ε > 0", "1e-4")
    if F_bt is not None and a is not None and b is not None:
        F = nl.ham_so(F_bt, [x])
        loi = [t for t in np.linspace(a, b, 41) if not np.isfinite(F([t]))]
        if loi:
            kt.them("canh_bao", "Miền xác định", f"F không xác định tại một số điểm của [a; b] (ví dụ x = {loi[0]:g})")
        else:
            kt.them("ok", "Miền xác định", "F xác định trên toàn đoạn [a; b]")
    with phai:
        kt.hien()
    if not nut_giai(k, kt):
        return
    F = nl.ham_so(F_bt, [x])
    F1 = lambda t: F([t])
    kq, log = chay_ghi(b06.chia_doi if bai == 6 else b07.lat_cat_vang, F1, a, b, eps=eps)
    hien_ket_luan(log)
    ve_1d(F1, a, b, kq[0] if kq else None)
    hien_log(log)


def ui_khong_rang_buoc(k, bai):
    """Bài 8, 9, 10, 11, 12."""
    o = ["F", "x0", "e"] + (["d"] if bai == 9 else [])
    chon_vi_du(k, bai, o)
    ten = "f(x)" if bai == 12 else "F(x)"
    trai, phai = st.columns(2)
    with trai:
        F_txt = o_nhap(f"Hàm {ten} =", f"{k}_F", GY_HAM)
        x0_txt = o_nhap("Điểm xuất phát x⁰", f"{k}_x0", GY_X0 + ". Số phần tử = số biến n")
        e_txt = o_nhap("Sai số ε", f"{k}_e", GY_EPS)
        if bai == 9:
            d_txt = o_nhap("Số gia ban đầu δ", f"{k}_d", "Bước thử ±δ theo từng trục (slide dùng `0.5`)")
        if bai == 10:
            ds_pp = ["Gradient - λ_k = argmin", "Gradient - Armijo",
                     "Gradient quán tính (F lồi)", "Gradient quán tính (F μ-lồi mạnh)"]
            pp = st.multiselect("Thuật toán", ds_pp, default=ds_pp, key=f"{k}_pp")
            cc1, cc2 = st.columns(2)
            st.session_state.setdefault(f"{k}_lam", "1")
            st.session_state.setdefault(f"{k}_th", "0.5")
            lam_txt = cc1.text_input("Armijo: λ ban đầu", key=f"{k}_lam")
            th_txt = cc2.text_input("Armijo: θ ∈ (0,1)", key=f"{k}_th")
            L_txt = cc1.text_input("Quán tính: L (trống = λ_max(H(x⁰)))", key=f"{k}_L")
            mu_txt = cc2.text_input("Quán tính: μ (trống = λ_min(H(x⁰)))", key=f"{k}_mu")
        if bai == 12:
            in_H = st.checkbox("In các ma trận H_k ở mỗi bước", True, key=f"{k}_H")
    kt = KiemTra()
    n = kt_n(kt, [F_txt])
    F_bt = x0 = None
    if n:
        bien = nl.tao_bien(n)
        F_bt = kt_bt(kt, F_txt, bien, ten)
        F = nl.ham_so(F_bt, bien) if F_bt is not None else None
        x0 = kt_vec(kt, x0_txt, n, "Điểm xuất phát x⁰", F)
    eps = kt_so(kt, e_txt, "ε", lambda v: v > 0, "cần ε > 0", "1e-6")
    if bai == 9:
        delta = kt_so(kt, d_txt, "δ", lambda v: v > 0, "cần δ > 0")
        if delta is not None and eps is not None and eps >= delta:
            kt.them("canh_bao", "δ và ε", "nên chọn ε nhỏ hơn δ")
    if bai == 10:
        if not pp:
            kt.them("loi", "Thuật toán", "chọn ít nhất một thuật toán")
        lam0 = kt_so(kt, lam_txt, "Armijo λ", lambda v: v > 0, "cần λ > 0")
        theta = kt_so(kt, th_txt, "Armijo θ", lambda v: 0 < v < 1, "cần 0 < θ < 1")
        if F_bt is not None and x0 is not None:
            H = np.array(sp.hessian(F_bt, bien).subs(dict(zip(bien, x0))), dtype=float)
            ev = np.linalg.eigvalsh(H)
            L = kt_so(kt, L_txt, "L", lambda v: v > 0, "cần L > 0") if L_txt.strip() else float(ev.max())
            mu = kt_so(kt, mu_txt, "μ", lambda v: v > 0, "cần μ > 0") if mu_txt.strip() else float(max(ev.min(), 1e-12))
            if not L_txt.strip() or not mu_txt.strip():
                kt.them("ok", "L, μ (tự tính)", f"giá trị riêng của H(x⁰): λ_min = {ev.min():.4g}, λ_max = {ev.max():.4g}"
                        f" ⇒ L = {L:.4g}, μ = {mu:.4g}")
    with phai:
        kt.hien()
    if not nut_giai(k, kt):
        return
    F = nl.ham_so(F_bt, bien)

    def giai():
        print(f"Bài toán:  min {ten} = {nl.dang_toan(F_bt)},  x⁰ = {b08.vt(x0)},  ε = {eps:g}\n")
        if bai == 8:
            return b08.gauss_seidel(F, x0, eps=eps)[0]
        if bai == 9:
            return b09.tim_kiem_truc_tiep(F, x0, delta=delta, eps=eps)[0]
        if bai == 10:
            Ff, dF = b10.chuan_bi(F_bt, bien)
            kq = None
            if ds_pp[0] in pp:
                kq = b10.gradient(Ff, dF, x0, phuong_phap=1, eps=eps)[0]
            if ds_pp[1] in pp:
                kq = b10.gradient(Ff, dF, x0, phuong_phap=2, lam0=lam0, theta=theta, eps=eps)[0]
            if ds_pp[2] in pp:
                kq = b10.gradient_quan_tinh(Ff, dF, x0, L, eps=eps)[0]
            if ds_pp[3] in pp:
                kq = b10.gradient_quan_tinh(Ff, dF, x0, L, mu=mu, eps=eps)[0]
            return kq
        if bai == 11:
            Ff, dF, d2F = b11.chuan_bi(F_bt, bien)
            return b11.newton(Ff, dF, d2F, x0, eps=eps)[0]
        Ff, dF = b12.chuan_bi(F_bt, bien)
        if np.linalg.norm(dF(x0)) == 0:
            print("∇f(x¹) = 0 ⇒ x¹ đã là điểm dừng.")
            return x0
        return b12.dfp(Ff, dF, x0, eps=eps, in_ma_tran=in_H)[0]
    x, log = chay_ghi(giai)
    hien_ket_luan(log)
    if n == 2 and x is not None:
        ve_2d(F, (), {"x⁰": tuple(x0), "x*": tuple(x)}, tieu_de="Các đường mức của F")
    hien_log(log)


def ui_frank_wolfe(k):
    chon_vi_du(k, 14, ["F", "rb", "x1"])
    trai, phai = st.columns(2)
    with trai:
        F_txt = o_nhap("Hàm F(x) = (lồi)", f"{k}_F", GY_HAM)
        rb_txt = o_nhap("Các ràng buộc tuyến tính của C", f"{k}_rb", GY_RB, cao=True)
        x1_txt = o_nhap("Phương án xuất phát x¹ ∈ C (trống = đơn hình hai pha)", f"{k}_x1",
                        "x¹ phải thỏa mọi ràng buộc và x¹ ≥ 0, ví dụ `0 0`")
    kt = KiemTra()
    n = kt_n(kt, [F_txt] + cac_dong(rb_txt))
    rb, x1 = [], None
    if n:
        bien = nl.tao_bien(n)
        F_bt = kt_bt(kt, F_txt, bien, "F(x)")
        rb = kt_rb_tuyen_tinh(kt, rb_txt, n, kieu="float")
        if x1_txt.strip():
            x = kt_vec(kt, x1_txt, n, "x¹")
            if x is not None and rb:
                vi_pham = [i + 1 for i, (a, d, bi) in enumerate(rb)
                           if (abs(float(np.dot(a, x)) - bi) > 1e-9 if d == "=" else ham_tuyen_tinh(a, d, bi)(x) > 1e-9)]
                if np.any(x < 0) or vi_pham:
                    kt.them("canh_bao", "x¹ ∈ C?", "x¹ không thuộc C" + (f" (vi phạm ràng buộc {vi_pham})" if vi_pham else
                            " (có thành phần âm)") + " ⇒ chương trình sẽ dùng đơn hình hai pha")
                else:
                    kt.them("ok", "x¹ ∈ C?", "x¹ thỏa mọi ràng buộc")
                    x1 = x
        else:
            kt.them("ok", "x¹", "để trống ⇒ tìm bằng đơn hình hai pha")
    with phai:
        kt.hien()
    if not nut_giai(k, kt):
        return
    so_bu = sum(d != "=" for _, d, _ in rb)
    A = np.zeros((len(rb), n + so_bu))
    b = np.array([bi for _, _, bi in rb], dtype=float)
    j = n
    for i, (a, d, _) in enumerate(rb):
        A[i, :n] = a
        if d != "=":
            A[i, j] = 1.0 if d == "<=" else -1.0
            j += 1
    x1_day_du = None
    if x1 is not None:
        bu = [(bi - float(np.dot(a, x1))) if d == "<=" else (float(np.dot(a, x1)) - bi)
              for a, d, bi in rb if d != "="]
        x1_day_du = np.r_[x1, bu]
    x, log = chay_ghi(b14.frank_wolfe, F_bt, bien, A, b, x1=x1_day_du)
    hien_ket_luan(log)
    if n == 2 and x is not None:
        ve_2d(nl.ham_so(F_bt, bien), [ham_tuyen_tinh(a, d, bb) for a, d, bb in rb], {"x*": tuple(x[:2])},
              x_khong_am=True, tieu_de="Tập C (tô màu) và các đường mức của F")
    hien_log(log)


def ui_rosen(k):
    chon_vi_du(k, 15, ["F", "g", "q", "x0"])
    trai, phai = st.columns(2)
    with trai:
        F_txt = o_nhap("Hàm F(x) = (lồi)", f"{k}_F", GY_HAM)
        g_txt = o_nhap("Các ràng buộc PHI TUYẾN g_i(x) ≤ 0", f"{k}_g",
                       "Mỗi dòng một ràng buộc có x², x1x2, log…: `8x1^2 + x2^2 <= 2`", cao=True, chieu_cao=80)
        q_txt = o_nhap("Đa diện Q ⊃ C (ràng buộc tuyến tính dạng ≤)", f"{k}_q",
                       "Ràng buộc tuyến tính của C + cận làm Q bị chặn (8x1² ≤ 2 ⇒ `x1 <= 1/2`). x ≥ 0 đã mặc định",
                       cao=True, chieu_cao=80)
        x0_txt = o_nhap("Điểm xuất phát x⁰ (điểm Slater)", f"{k}_x0", "Cần g_i(x⁰) < 0, ví dụ `0 0`")
    kt = KiemTra()
    n = kt_n(kt, [F_txt] + cac_dong(g_txt) + cac_dong(q_txt))
    if n:
        bien = nl.tao_bien(n)
        F_bt = kt_bt(kt, F_txt, bien, "F(x)")
        g = kt_rb_phi_tuyen(kt, g_txt, bien)
        rb = kt_rb_tuyen_tinh(kt, q_txt, n, cac_dau=("<=",), kieu="float", ten="Q")
        x0 = kt_vec(kt, x0_txt, n, "x⁰")
        if x0 is not None and kt.dat:
            gv = [float(gi.subs(dict(zip(bien, x0)))) for gi in g]
            A_q = np.array([a for a, _, _ in rb], dtype=float).reshape(len(rb), n)
            b_q = np.array([bi for _, _, bi in rb], dtype=float)
            if any(v >= 0 for v in gv):
                kt.them("loi", "Điều kiện Slater", "cần g_i(x⁰) < 0, đang có g(x⁰) = " + ", ".join(f"{v:g}" for v in gv))
            elif np.any(x0 < 0) or np.any(A_q @ x0 > b_q + 1e-12):
                kt.them("loi", "x⁰ ∈ Q?", "x⁰ phải ≥ 0 và thỏa các ràng buộc của Q")
            else:
                kt.them("ok", "Điều kiện Slater", "g(x⁰) = " + ", ".join(f"{v:g}" for v in gv) + " < 0 và x⁰ ∈ Q")
    with phai:
        kt.hien()
    if not nut_giai(k, kt):
        return
    x, log = chay_ghi(b15.rosen_murtagh_sargent, F_bt, bien, g, A_q, b_q, x0)
    hien_ket_luan(log)
    if n == 2 and x is not None:
        rbf = [ham_tuyen_tinh(a, d, bb) for a, d, bb in rb] + [nl.ham_so(gi, bien) for gi in g]
        ve_2d(nl.ham_so(F_bt, bien), rbf, {"x⁰": tuple(x0), "x*": tuple(x)}, x_khong_am=True,
              tieu_de="Tập C (tô màu) và các đường mức của F")
    hien_log(log)


def ui_newton_rb(k):
    chon_vi_du(k, 16, ["F", "rb", "xa", "xb"])
    st.session_state.setdefault(f"{k}_tt", "Cả hai")
    trai, phai = st.columns(2)
    with trai:
        f_txt = o_nhap("Hàm f(x) = (lồi, khả vi cấp 2)", f"{k}_F", GY_HAM + ". Σ phải viết khai triển")
        rb_txt = o_nhap("Các ràng buộc đẳng thức Ax = b", f"{k}_rb", "Mỗi dòng một phương trình: `x1 + x2 + x3 + x4 = 1`",
                        cao=True, chieu_cao=80)
        tt = st.radio("Thuật toán", ["Cả hai", "(a) 4.2.1 - x⁰ chấp nhận được", "(b) 4.2.3 - x⁰ bất kỳ"],
                      horizontal=True, key=f"{k}_tt")
        xa_txt = o_nhap("(a) x⁰ chấp nhận được (Ax⁰ = b)", f"{k}_xa", "Thay vào từng phương trình phải đúng")
        xb_txt = o_nhap("(b) x⁰ bất kỳ thuộc miền xác định của f", f"{k}_xb", "Hàm có log(xᵢ) thì cần mọi xᵢ > 0")
    chay_a, chay_b = tt != "(b) 4.2.3 - x⁰ bất kỳ", tt != "(a) 4.2.1 - x⁰ chấp nhận được"
    kt = KiemTra()
    n = kt_n(kt, [f_txt] + cac_dong(rb_txt))
    if n:
        bien = nl.tao_bien(n)
        f_bt = kt_bt(kt, f_txt, bien, "f(x)")
        Fa = nl.ham_so(f_bt, bien) if f_bt is not None else None
        rb = kt_rb_tuyen_tinh(kt, rb_txt, n, cac_dau=("=",), kieu="float", bo_dk_dau=False, ten="Ax = b")
        if rb:
            A = np.array([a for a, _, _ in rb], dtype=float)
            b = np.array([bi for _, _, bi in rb], dtype=float)
            if np.linalg.matrix_rank(A) < len(rb):
                kt.them("loi", "rank A", "< số ràng buộc: có phương trình phụ thuộc tuyến tính, hãy bỏ bớt")
        if chay_a:
            xa = kt_vec(kt, xa_txt, n, "(a) x⁰", Fa)
            if xa is not None and rb:
                r = A @ xa - b
                if np.linalg.norm(r) > 1e-9:
                    kt.them("loi", "(a) Ax⁰ = b?", f"Ax⁰ − b = ({'; '.join(f'{v:g}' for v in r)}) ≠ 0. "
                            f"Gợi ý một nghiệm: A⁺b = {b16.vt(np.linalg.pinv(A) @ b)}")
                else:
                    kt.them("ok", "(a) Ax⁰ = b?", "đúng, x⁰ chấp nhận được")
        if chay_b:
            xb = kt_vec(kt, xb_txt, n, "(b) x⁰", Fa)
    with phai:
        kt.hien()
    if not nut_giai(k, kt):
        return
    mien = lambda x: np.isfinite(Fa(x))

    def giai():
        f, df, d2f, _ = b16.chuan_bi(f_bt, bien, mien=mien)
        x = None
        if chay_a:
            print("\n(a) Thuật toán 4.2.1 - điểm xuất phát chấp nhận được")
            x = b16.newton_chap_nhan_duoc(f, df, d2f, mien, A, b, xa)[0]
        if chay_b:
            print("\n(b) Thuật toán 4.2.3 - điểm xuất phát bất kỳ")
            x = b16.newton_xuat_phat_bat_ky(f, df, d2f, mien, A, b, xb)[0]
        return x
    x, log = chay_ghi(giai)
    hien_ket_luan(log)
    hien_log(log)


def ui_ham_chan(k):
    chon_vi_du(k, 17, ["F", "g", "eq", "x0"])
    for t, v in (("tau", "1"), ("l", "10"), ("e", "1e-6")):
        st.session_state.setdefault(f"{k}_{t}", v)
    trai, phai = st.columns(2)
    with trai:
        f_txt = o_nhap("Hàm f(x) = (lồi)", f"{k}_F", GY_HAM)
        g_txt = o_nhap("Các ràng buộc bất đẳng thức g_i(x) ≤ 0", f"{k}_g",
                       "Mỗi dòng một ràng buộc. CHÚ Ý: bài này KHÔNG mặc định x ≥ 0 — cần thì nhập `x1 >= 0`…",
                       cao=True)
        eq_txt = o_nhap("Các ràng buộc đẳng thức Ax = b (có thể trống)", f"{k}_eq", "Ví dụ `x1 + x2 + x3 = 1`",
                        cao=True, chieu_cao=70)
        x0_txt = o_nhap("Điểm chấp nhận được chặt x⁰ (trống = tự tìm)", f"{k}_x0",
                        "Cần g_i(x⁰) < 0 thực sự và Ax⁰ = b, ví dụ `0.1 0.1`")
        cc = st.columns(3)
        tau_txt = cc[0].text_input("τ ban đầu", key=f"{k}_tau")
        l_txt = cc[1].text_input("Hệ số tăng l", key=f"{k}_l")
        e_txt = cc[2].text_input("ε (dừng khi m/τ < ε)", key=f"{k}_e")
    kt = KiemTra()
    n = kt_n(kt, [f_txt] + cac_dong(g_txt) + cac_dong(eq_txt))
    x0 = None
    if n:
        bien = nl.tao_bien(n)
        f_bt = kt_bt(kt, f_txt, bien, "f(x)")
        g = kt_rb_phi_tuyen(kt, g_txt, bien)
        rb = kt_rb_tuyen_tinh(kt, eq_txt, n, cac_dau=("=",), kieu="float", bo_dk_dau=False, ten="Ax = b",
                              bat_buoc=False)
        A = np.array([a for a, _, _ in rb], dtype=float) if rb else None
        b = np.array([bi for _, _, bi in rb], dtype=float) if rb else None
        if g:
            kt.them("ok", "m", f"= {len(g)} ràng buộc bất đẳng thức (dùng trong tiêu chuẩn dừng m/τ < ε)")
        if x0_txt.strip():
            x0 = kt_vec(kt, x0_txt, n, "x⁰")
            if x0 is not None and g:
                gv = [float(gi.subs(dict(zip(bien, x0)))) for gi in g]
                if any(v >= 0 for v in gv) or (A is not None and np.linalg.norm(A @ x0 - b) > 1e-9):
                    kt.them("canh_bao", "x⁰ chấp nhận được chặt?", "không (g(x⁰) = " + ", ".join(f"{v:g}" for v in gv)
                            + ") ⇒ chương trình sẽ tự tìm theo Chú ý của TT 4.2.4")
                    x0 = None
                else:
                    kt.them("ok", "x⁰ chấp nhận được chặt?", "có: g(x⁰) = " + ", ".join(f"{v:g}" for v in gv) + " < 0")
        else:
            kt.them("ok", "x⁰", "để trống ⇒ tự tìm (x_s = A⁺b, nếu cần giải bài toán tăng cường)")
    tau = kt_so(kt, tau_txt, "τ", lambda v: v > 0, "cần τ > 0")
    l = kt_so(kt, l_txt, "l", lambda v: v > 1, "cần l > 1")
    eps = kt_so(kt, e_txt, "ε", lambda v: v > 0, "cần ε > 0")
    with phai:
        kt.hien()
    if not nut_giai(k, kt):
        return

    def giai():
        x_bd = x0 if x0 is not None else b17.tim_diem_chap_nhan_chat(g, bien, A, b)
        if x_bd is None:
            return None, None
        return x_bd, b17.ham_chan_newton(b17.BaiToan(f_bt, g, bien), A, b, x_bd, tau=tau, l=l, eps=eps)
    (x_bd, x), log = chay_ghi(giai)
    hien_ket_luan(log)
    if n == 2 and x is not None:
        ve_2d(nl.ham_so(f_bt, bien), [nl.ham_so(gi, bien) for gi in g], {"x⁰": tuple(x_bd), "x*": tuple(x)},
              tieu_de="Miền chấp nhận được (tô màu) và các đường mức của f")
    hien_log(log)


def ui_beale(k):
    chon_vi_du(k, 18, ["F", "rb"])
    trai, phai = st.columns(2)
    with trai:
        F_txt = o_nhap("Hàm F(x) = (đa thức bậc hai lồi)", f"{k}_F",
                       "Ví dụ `20x1^2 + 5x2^2 - 18x1x2 - 20x1 - 50x2`; chương trình tự tách p₀, p, C")
        rb_txt = o_nhap("Các ràng buộc dạng ≤ (vế phải ≥ 0)", f"{k}_rb", "Mỗi dòng `vế trái <= b`, b ≥ 0. x ≥ 0 đã mặc định",
                        cao=True, chieu_cao=80)
    kt = KiemTra()
    n = kt_n(kt, [F_txt] + cac_dong(rb_txt))
    if n:
        bien = nl.tao_bien(n)
        F_bt = kt_bt(kt, F_txt, bien, "F(x)")
        if F_bt is not None:
            try:
                if sp.Poly(F_bt, *bien).total_degree() > 2:
                    kt.them("loi", "Bậc của F", "F phải là đa thức bậc ≤ 2")
                else:
                    H = sp.hessian(F_bt, bien)
                    zero = {v: 0 for v in bien}
                    Cm = [[sp.nsimplify(H[i, j] / 2) for j in range(n)] for i in range(n)]
                    p = [sp.nsimplify(sp.diff(F_bt, v).subs(zero)) for v in bien]
                    p0 = sp.nsimplify(F_bt.subs(zero))
                    kt.them("ok", "Tách F = p₀ + ⟨p, x⟩ + ⟨x, Cx⟩",
                            f"$p_0 = {sp.latex(p0)},\\ p = {sp.latex(sp.Matrix(p).T)},\\ C = {sp.latex(sp.Matrix(Cm))}$")
                    if min(np.linalg.eigvalsh(np.array(Cm, dtype=float))) < -1e-12:
                        kt.them("canh_bao", "Tính lồi", "C không nửa xác định dương ⇒ F không lồi, kết quả chỉ là điểm dừng")
                    else:
                        kt.them("ok", "Tính lồi", "C nửa xác định dương ⇒ F lồi")
            except sp.PolynomialError:
                kt.them("loi", "Bậc của F", "F phải là đa thức bậc hai (không chứa log, exp…)")
        rb = kt_rb_tuyen_tinh(kt, rb_txt, n, cac_dau=("<=",))
        if any(bi < 0 for _, _, bi in rb):
            kt.them("loi", "Vế phải", "cần b_i ≥ 0 để có cơ sở xuất phát x_{n+i} = b_i")
    with phai:
        kt.hien()
    if not nut_giai(k, kt):
        return
    fr = lambda v: Fraction(int(sp.numer(v)), int(sp.denom(v)))
    kq, log = chay_ghi(b18.don_hinh_beale, fr(p0), [fr(v) for v in p], [[fr(v) for v in r] for r in Cm],
                       [a for a, _, _ in rb], [bi for _, _, bi in rb])
    hien_ket_luan(log)
    x = kq[0] if kq else None
    if n == 2 and x is not None:
        ve_2d(nl.ham_so(F_bt, bien), [ham_tuyen_tinh(a, d, bb) for a, d, bb in rb],
              {"x*": (float(x[0]), float(x[1]))}, x_khong_am=True, tieu_de="Miền ràng buộc và các đường mức của F")
    hien_log(log)


# ===========================================================================
# DANH SÁCH BÀI VÀ BỐ CỤC TRANG
# ===========================================================================
DS_BAI = {
    1: ("Bài 1. Thuật toán đơn hình", "Quy hoạch tuyến tính", b01, lambda k: ui_qhtt(k, 1)),
    2: ("Bài 2. Đơn hình hai pha", "Quy hoạch tuyến tính", b02, lambda k: ui_qhtt(k, 2)),
    3: ("Bài 3. Phương pháp hàm phạt (M)", "Quy hoạch tuyến tính", b03, lambda k: ui_qhtt(k, 3)),
    6: ("Bài 6. Phương pháp chia đôi", "Cực tiểu hàm một biến", b06, lambda k: ui_mot_bien(k, 6)),
    7: ("Bài 7. Phương pháp lát cắt vàng", "Cực tiểu hàm một biến", b07, lambda k: ui_mot_bien(k, 7)),
    8: ("Bài 8. Gauss-Seidel", "Phi tuyến không ràng buộc", b08, lambda k: ui_khong_rang_buoc(k, 8)),
    9: ("Bài 9. Tìm kiếm trực tiếp (Hooke-Jeeves)", "Phi tuyến không ràng buộc", b09, lambda k: ui_khong_rang_buoc(k, 9)),
    10: ("Bài 10. Gradient, Gradient quán tính", "Phi tuyến không ràng buộc", b10, lambda k: ui_khong_rang_buoc(k, 10)),
    11: ("Bài 11. Newton", "Phi tuyến không ràng buộc", b11, lambda k: ui_khong_rang_buoc(k, 11)),
    12: ("Bài 12. Tựa Newton (DFP)", "Phi tuyến không ràng buộc", b12, lambda k: ui_khong_rang_buoc(k, 12)),
    14: ("Bài 14. Frank-Wolfe", "Quy hoạch lồi", b14, ui_frank_wolfe),
    15: ("Bài 15. Rosen-Murtagh-Sargent", "Quy hoạch lồi", b15, ui_rosen),
    16: ("Bài 16. Newton với ràng buộc Ax = b", "Quy hoạch lồi", b16, ui_newton_rb),
    17: ("Bài 17. Hàm chắn Newton", "Quy hoạch lồi", b17, ui_ham_chan),
    18: ("Bài 18. Đơn hình Beale (QHTP)", "Quy hoạch lồi", b18, ui_beale),
}

with st.sidebar:
    st.title("📐 BTL Tối ưu hóa")
    st.caption("1) Chọn bài  2) Chọn / sửa dữ liệu  3) Xem bảng kiểm tra  4) Bấm ▶ Giải")
    lua_chon = list(DS_BAI)
    so_bai = st.radio("Bài toán", lua_chon, format_func=lambda s: DS_BAI[s][0], key="chon_bai",
                      captions=[DS_BAI[s][1] for s in lua_chon])
    st.divider()
    st.caption("Chủ đề 4, 5, 13 chỉ yêu cầu trình bày lý thuyết nên không có trong giao diện.")

ten, nhom, mod, ui = DS_BAI[so_bai]
k = f"b{so_bai}"
st.header(ten)
st.caption(nhom + " · gõ vào ô bên trái, bảng 🔍 bên phải cho biết ngay dữ liệu đúng hay sai")

tab_giai, tab_hd, tab_lt = st.tabs(["✏️ Nhập & giải", "❓ Hướng dẫn nhập", "📖 Thuật toán (lý thuyết)"])
with tab_giai:
    try:
        ui(k)
    except Exception:
        st.error("Đã xảy ra lỗi khi giải. Kiểm tra lại dữ liệu nhập.")
        st.code(traceback.format_exc(), language=None)
with tab_hd:
    theo_bai, chung = doc_huong_dan()
    if so_bai in theo_bai:
        st.markdown(theo_bai[so_bai])
    st.divider()
    st.markdown(chung)
    st.info("Trên giao diện: số biến n và số ràng buộc m được ĐẾM TỰ ĐỘNG từ các biểu thức bạn nhập; "
            "mỗi ràng buộc gõ trên một dòng.")
with tab_lt:
    st.code((mod.__doc__ or "").strip(), language=None)
