"""
BÀI 6. PHƯƠNG PHÁP CHIA ĐÔI (BISECTION) TÌM CỰC TIỂU HÀM MỘT BIẾN
(Theo slide "Quy hoạch phi tuyến 2", mục 3.2.1.1)

Xét bài toán:   F(x) → min ,  x ∈ [a; b].
Giả sử cần tìm cực tiểu địa phương của F(x) trong [a; b].

Bước khởi tạo. Chọn sai số ε > 0, f = min{F(a), F(b)} = F(x*).
Bước lặp thứ k.
  Bước 1. Tính x̄ = (a + b)/2 ,  f = min{f, F(x̄)}.
  Bước 2. Chia đôi hai đoạn [a; x̄], [x̄; b] bởi hai điểm chia x1, x2.
          Tính z1 = F(x1), z2 = F(x2),  f = min{f, z1, z2} = F(x*).
          a) Nếu x* ∈ [x1; x2] thì đặt a = x1, b = x2.
             (Trong chương trình: nếu x* trùng x1 hoặc x2 thì cực tiểu có thể
              nằm ngoài [x1; x2], nên khi đó dùng trường hợp b) hoặc c).)
          b) Nếu x* ∈ [a; x̄]   thì đặt b = x̄.
          c) Nếu x* ∈ [x̄; b]   thì đặt a = x̄.
  Lặp lại cho đến khi |a − b| < ε.

Nhận xét: mỗi bước lặp độ dài đoạn [a; b] giảm ít nhất một nửa nên
phương pháp hội tụ sau không quá log₂((b − a)/ε) bước lặp.
"""

import math


def chia_doi(F, a, b, eps=1e-4, in_bang=True):
    # ---- Bước khởi tạo ----
    if F(a) <= F(b):
        x_sao, f = a, F(a)
    else:
        x_sao, f = b, F(b)
    if in_bang:
        print(f"Bước khởi tạo: ε = {eps}, f = min{{F(a), F(b)}} = {f:.6f} tại x* = {x_sao:.6f}")
        print(f"Số bước lặp dự kiến ≤ log₂((b−a)/ε) = {math.log2((b - a) / eps):.2f}\n")
        print(f"{'k':>3} {'a':>10} {'b':>10} {'x̄':>10} {'x1':>10} {'x2':>10}"
              f" {'F(x̄)':>10} {'z1':>10} {'z2':>10} {'x*':>10} {'f':>10}  TH")
    k = 0
    while abs(b - a) >= eps:
        k += 1
        a_cu, b_cu = a, b
        # ---- Bước 1 ----
        x_tb = (a + b) / 2
        F_tb = F(x_tb)
        if F_tb < f:
            f, x_sao = F_tb, x_tb
        # ---- Bước 2 ----
        x1 = (a + x_tb) / 2
        x2 = (x_tb + b) / 2
        z1, z2 = F(x1), F(x2)
        if z1 < f:
            f, x_sao = z1, x1
        if z2 < f:
            f, x_sao = z2, x2
        if x1 < x_sao < x2:          # a) x* ∈ (x1; x2)  (x* là điểm giữa x̄)
            a, b, th = x1, x2, "a"
        elif x_sao <= x1:           # b) x* ∈ [a; x̄]
            b, th = x_tb, "b"
        else:                       # c) x* ∈ [x̄; b]
            a, th = x_tb, "c"
        if in_bang:
            print(f"{k:>3} {a_cu:>10.6f} {b_cu:>10.6f} {x_tb:>10.6f} {x1:>10.6f} {x2:>10.6f}"
                  f" {F_tb:>10.6f} {z1:>10.6f} {z2:>10.6f} {x_sao:>10.6f} {f:>10.6f}  {th})")
    if in_bang:
        print(f"\n|a − b| = {abs(b - a):.2e} < ε ⇒ dừng sau {k} bước lặp.")
        print(f"Nghiệm xấp xỉ: x* ≈ {x_sao:.6f},  F(x*) ≈ {f:.6f}")
    return x_sao, f


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    print("=" * 100)
    print("VÍ DỤ 1 (trong slide). Tìm cực tiểu hàm F(x) = x³ − 2x² trên [−1; 1].")
    print("=" * 100)
    chia_doi(lambda x: x ** 3 - 2 * x ** 2, -1, 1, eps=1e-3)

    print("\n" + "=" * 100)
    print("VÍ DỤ 2. Tìm cực tiểu hàm F(x) = x⁴ − 14x³ + 60x² − 70x trên [0; 2].")
    print("(Nghiệm cực tiểu nằm trong khoảng, F'(x*) = 0 tại x* ≈ 0.7808)")
    print("=" * 100)
    chia_doi(lambda x: x ** 4 - 14 * x ** 3 + 60 * x ** 2 - 70 * x, 0, 2, eps=1e-4)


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
    chia_doi(F, a, b, eps=eps)


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 6. PHƯƠNG PHÁP CHIA ĐÔI TÌM CỰC TIỂU HÀM MỘT BIẾN", vi_du_mau, nhap_va_giai, HUONG_DAN)
