"""
BÀI 7. PHƯƠNG PHÁP LÁT CẮT VÀNG TÌM CỰC TIỂU HÀM MỘT BIẾN
(Theo slide "Quy hoạch phi tuyến 2", mục 3.2.1.2)

Giả sử cần tìm một nghiệm cực tiểu địa phương của F(x) trong khoảng [a, b]
với sai số ε cho trước.
Gọi  F1 = (3 − √5)/2 ≈ 0.38197  và  F2 = 1 − F1 = (√5 − 1)/2 ≈ 0.61803.
Ta thấy F1 = F2².

Bước 1. Chia [a, b] thành 3 đoạn bởi hai điểm chia x1 và x2 với:
          x1 = a + F1(b − a),  z1 = F(x1)
          x2 = a + F2(b − a),  z2 = F(x2)
Bước 2. Nếu z1 ≤ z2 thì sang Bước 3; ngược lại, nếu z1 > z2 thì sang Bước 4.
Bước 3. Đặt b = x2 và a không đổi.
        - Nếu b − a ≤ ε thì dừng và x1 là lời giải xấp xỉ.
        - Nếu b − a > ε thì chia [a, b] bởi hai điểm chia mới:
              x2' = x1 ,  x1' = a + F1(b − a) ,  z2' = z1 ,  z1' = F(x1')
          rồi quay lại Bước 2.
Bước 4. Đặt a = x1 và b không đổi.
        - Nếu b − a ≤ ε thì dừng và x2 là nghiệm xấp xỉ.
        - Nếu b − a > ε thì chia [a, b] bởi hai điểm chia mới:
              x1' = x2 ,  x2' = a + F2(b − a) ,  z1' = z2 ,  z2' = F(x2')
          rồi quay lại Bước 2.

Nhận xét: mỗi bước lặp có một điểm chia mới trùng với điểm chia cũ nên
chỉ phải tính lại giá trị hàm tại một điểm.
"""

import math

F1 = (3 - math.sqrt(5)) / 2
F2 = (math.sqrt(5) - 1) / 2


def lat_cat_vang(F, a, b, eps=1e-4, in_bang=True):
    # ---- Bước 1 ----
    x1 = a + F1 * (b - a)
    x2 = a + F2 * (b - a)
    z1, z2 = F(x1), F(x2)
    so_lan_tinh_F = 2
    if in_bang:
        print(f"F1 = (3 − √5)/2 = {F1:.5f},  F2 = (√5 − 1)/2 = {F2:.5f}")
        print(f"\n{'k':>3} {'a':>10} {'b':>10} {'x1':>10} {'x2':>10} {'z1':>11} {'z2':>11}  Bước")
    k = 0
    while True:
        k += 1
        # ---- Bước 2 ----
        if z1 <= z2:
            buoc = "3"
        else:
            buoc = "4"
        if in_bang:
            print(f"{k:>3} {a:>10.6f} {b:>10.6f} {x1:>10.6f} {x2:>10.6f} {z1:>11.6f} {z2:>11.6f}"
                  f"  z1 {'≤' if buoc == '3' else '>'} z2 → B{buoc}")
        if buoc == "3":
            # ---- Bước 3 ----
            b = x2
            if b - a <= eps:
                x_sao, f = x1, z1
                break
            x2, z2 = x1, z1
            x1 = a + F1 * (b - a)
            z1 = F(x1)
        else:
            # ---- Bước 4 ----
            a = x1
            if b - a <= eps:
                x_sao, f = x2, z2
                break
            x1, z1 = x2, z2
            x2 = a + F2 * (b - a)
            z2 = F(x2)
        so_lan_tinh_F += 1
    if in_bang:
        print(f"\nb − a = {b - a:.2e} ≤ ε ⇒ dừng sau {k} bước lặp "
              f"(chỉ tính F {so_lan_tinh_F} lần).")
        print(f"Nghiệm xấp xỉ: x* ≈ {x_sao:.6f},  F(x*) ≈ {f:.6f}")
    return x_sao, f


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    print("=" * 90)
    print("VÍ DỤ 1. Tìm cực tiểu hàm F(x) = x³ − 2x² trên [−1; 1]  (so sánh với Bài 6).")
    print("=" * 90)
    lat_cat_vang(lambda x: x ** 3 - 2 * x ** 2, -1, 1, eps=1e-3)

    print("\n" + "=" * 90)
    print("VÍ DỤ 2. Tìm cực tiểu hàm F(x) = x⁴ − 14x³ + 60x² − 70x trên [0; 2].")
    print("=" * 90)
    lat_cat_vang(lambda x: x ** 4 - 14 * x ** 3 + 60 * x ** 2 - 70 * x, 0, 2, eps=1e-4)


# ---------------------------------------------------------------------------
# NHẬP DỮ LIỆU TỪ BÀN PHÍM (có hướng dẫn từng bước)
# ---------------------------------------------------------------------------
HUONG_DAN = """\
BÀI TOÁN:  F(x) → min,  x ∈ [a; b]   (hàm MỘT biến, ký hiệu biến là x)
Chương trình sẽ hỏi lần lượt 4 bước; trước mỗi bước có khung giải thích cách xác định."""


def nhap_va_giai():
    import math
    import sympy as sp
    import nhap_lieu as nl
    x = sp.Symbol("x")
    nl.buoc(1, 4, "HÀM MỤC TIÊU F(x)",
            "Hàm MỘT biến, biến ký hiệu là x (không phải x1).",
            "Viết như viết tay: lũy thừa ^, nhân * hoặc viết liền (2x, 3(x-1)^2), hàm log, exp, sqrt, sin, cos.",
            "Ví dụ đề: F(x) = x³ − 2x²             ⇒ gõ:  x^3 - 2x^2",
            "          F(x) = x⁴ − 14x³ + 60x² − 70x ⇒ gõ:  x^4 - 14x^3 + 60x^2 - 70x")
    F_bt = nl.doc_bieu_thuc("Hàm F(x) =", [x], "x^4 - 14x^3 + 60x^2 - 70x")
    nl.buoc(2, 4, "ĐẦU MÚT TRÁI a CỦA KHOẢNG [a; b]",
            "Lấy theo đề: 'tìm cực tiểu trên [a; b]'. Ví dụ đề cho [−1; 1] ⇒ a = -1.",
            "Nếu đề không cho khoảng: chọn [a; b] chứa điểm cực tiểu và trên đó F chỉ có MỘT",
            "cực tiểu (F đơn mốt), ví dụ dựa vào đồ thị hoặc dấu của F'(x).")
    a = nl.doc_so("Đầu mút trái a", 0)
    nl.buoc(3, 4, "ĐẦU MÚT PHẢI b",
            "b > a, lấy theo đề. Ví dụ đề cho [−1; 1] ⇒ b = 1.")
    b = nl.doc_so("Đầu mút phải b", 2, dieu_kien=lambda v: v > a, bao_loi="cần b > a")
    nl.buoc(4, 4, "SAI SỐ ε",
            "Thuật toán dừng khi độ dài khoảng chứa nghiệm < ε (nghiệm sai lệch không quá ε).",
            "Số bước lặp xấp xỉ: chia đôi ≈ log₂((b−a)/ε); lát cắt vàng ≈ ln((b−a)/ε)/ln(1.618).",
            "Thường chọn 1e-3 ... 1e-6.  Ví dụ: 1e-4")
    eps = nl.doc_so("Sai số ε", "1e-4", dieu_kien=lambda v: v > 0, bao_loi="cần ε > 0")
    f_so = sp.lambdify(x, F_bt, "math")

    def F(t):
        try:
            v = complex(f_so(t))
            return v.real if abs(v.imag) < 1e-12 and math.isfinite(v.real) else math.inf
        except (ValueError, ZeroDivisionError, OverflowError):
            return math.inf
    print(f"\nBài toán:  F(x) = {nl.dang_toan(F_bt)} → min,   x ∈ [{nl.ps(a)}; {nl.ps(b)}],   ε = {eps:g}\n")
    lat_cat_vang(F, a, b, eps=eps)


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 7. PHƯƠNG PHÁP LÁT CẮT VÀNG TÌM CỰC TIỂU HÀM MỘT BIẾN", vi_du_mau, nhap_va_giai, HUONG_DAN)
