"""
BÀI 8. PHƯƠNG PHÁP GAUSS-SEIDEL (TỤT THEO TRỤC TỌA ĐỘ) TÌM CỰC TIỂU HÀM n BIẾN
(Theo slide "Quy hoạch phi tuyến 2", mục 3.2.2.1)

Xét bài toán QHPT: tìm  min F(x),  x ∈ ℝⁿ  với sai số ε > 0.

Bước khởi tạo. Chọn điểm xuất phát x⁰ = (x⁰₁, x⁰₂, ..., x⁰ₙ), k = 0.
Bước lặp k = 1, 2, 3, ...
  - Đặt u⁰ = x^{k−1}.
  - Thay đổi lời giải u⁰ → u¹ theo hướng e₁ (e_i là các vector đơn vị):
        λ₁ = argmin{ F(u⁰ + λe₁) | λ ∈ ℝ } ;   u¹ = u⁰ + λ₁e₁
  - Thay đổi lời giải u¹ → u² theo hướng e₂:
        λ₂ = argmin{ F(u¹ + λe₂) | λ ∈ ℝ } ;   u² = u¹ + λ₂e₂
    ...
  - Thay đổi lời giải u^{n−1} → uⁿ theo hướng eₙ:
        λₙ = argmin{ F(u^{n−1} + λeₙ) | λ ∈ ℝ } ;  uⁿ = u^{n−1} + λₙeₙ
  Ta được lời giải xấp xỉ mới xᵏ = uⁿ.
  Lặp lại cho tới khi ‖xᵏ − x^{k−1}‖ < ε.

Nhận xét: mỗi bước lặp phải giải n bài toán cực tiểu hàm một biến, ở đây
dùng phương pháp lát cắt vàng (Bài 7) kết hợp tìm khoảng chứa nghiệm.
"""

import math
import numpy as np

F1 = (3 - math.sqrt(5)) / 2
F2 = (math.sqrt(5) - 1) / 2


def vt(x, nd=6):
    """In vector dạng (x1; x2; ...; xn) như giáo trình."""
    return "(" + "; ".join(f"{round(float(v), nd) + 0.0:g}" for v in x) + ")"


def lat_cat_vang(phi, a, b, eps=1e-10):
    """Phương pháp lát cắt vàng (Bài 7) tìm cực tiểu φ trên [a, b]."""
    x1, x2 = a + F1 * (b - a), a + F2 * (b - a)
    z1, z2 = phi(x1), phi(x2)
    while b - a > eps:
        if z1 <= z2:
            b, x2, z2 = x2, x1, z1
            x1 = a + F1 * (b - a)
            z1 = phi(x1)
        else:
            a, x1, z1 = x1, x2, z2
            x2 = a + F2 * (b - a)
            z2 = phi(x2)
    return (a + b) / 2


def argmin_1_bien(phi, h=1.0):
    """λ = argmin{φ(λ) | λ ∈ ℝ}: tìm khoảng [a, b] chứa cực tiểu rồi
    dùng lát cắt vàng."""
    f0 = phi(0.0)
    if phi(h) < f0:
        huong = 1.0
    elif phi(-h) < f0:
        huong = -1.0
    else:
        return lat_cat_vang(phi, -h, h)
    a, t = 0.0, h
    while phi(huong * 2 * t) < phi(huong * t):   # mở rộng bước gấp đôi
        a, t = t, 2 * t
    lo, hi = sorted((huong * a, huong * 2 * t))
    return lat_cat_vang(phi, lo, hi)


def gauss_seidel(F, x0, eps=1e-6, max_lap=100, in_bang=True):
    x = np.array(x0, dtype=float)
    n = len(x)
    if in_bang:
        print(f"Bước khởi tạo: x⁰ = {vt(x)},  F(x⁰) = {F(x):.6f}")
    for k in range(1, max_lap + 1):
        u = x.copy()                                   # u⁰ = x^{k−1}
        if in_bang:
            print(f"\nBước lặp k = {k}:  u⁰ = x^{k - 1} = {vt(u)}")
        for i in range(n):
            e = np.zeros(n)
            e[i] = 1.0                                 # vector đơn vị e_i
            lam = argmin_1_bien(lambda t: F(u + t * e))
            u = u + lam * e                            # uⁱ = u^{i−1} + λᵢeᵢ
            if in_bang:
                print(f"   λ{i + 1} = argmin F(u{i} + λe{i + 1}) = {lam:+.6f}"
                      f"  ⇒  u{i + 1} = {vt(u)},  F(u{i + 1}) = {F(u):.6f}")
        x_moi = u                                      # xᵏ = uⁿ
        sai_so = np.linalg.norm(x_moi - x)
        if in_bang:
            print(f"   x^{k} = {vt(x_moi)},  ‖x^{k} − x^{k - 1}‖ = {sai_so:.2e}")
        x = x_moi
        if sai_so < eps:
            if in_bang:
                print(f"\n‖xᵏ − x^(k−1)‖ < ε = {eps} ⇒ dừng.")
                print(f"Kết luận: x* ≈ {vt(x)},  F* ≈ {F(x):.6f}")
            return x, F(x)
    print("Đạt số bước lặp tối đa.")
    return x, F(x)


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    print("=" * 80)
    print("VÍ DỤ 1 (trong slide). Giải bài toán  Min F(x) = 4(x1 − 5)² + (x2 − 6)²,")
    print("xuất phát x⁰ = (8, 9).")
    print("=" * 80)
    gauss_seidel(lambda x: 4 * (x[0] - 5) ** 2 + (x[1] - 6) ** 2, [8, 9])

    print("\n" + "=" * 80)
    print("VÍ DỤ 2 (hàm có số hạng chéo x1x2 - cần nhiều bước lặp):")
    print("  Min F(x) = x1² + 2x2² + x3² + x1x2 − x2x3 − 4x1 − 3x3,  x⁰ = (0, 0, 0)")
    print("=" * 80)
    F2_vd = lambda x: (x[0] ** 2 + 2 * x[1] ** 2 + x[2] ** 2 + x[0] * x[1]
                       - x[1] * x[2] - 4 * x[0] - 3 * x[2])
    gauss_seidel(F2_vd, [0, 0, 0], eps=1e-6)


# ---------------------------------------------------------------------------
# NHẬP DỮ LIỆU TỪ BÀN PHÍM (có hướng dẫn từng bước)
# ---------------------------------------------------------------------------
HUONG_DAN = """\
BÀI TOÁN:  F(x) → min,  x = (x1, ..., xn) ∈ ℝⁿ   (không ràng buộc)
Chương trình sẽ hỏi lần lượt các bước; trước mỗi bước có khung giải thích cách xác định."""


def nhap_chung(T, F_mau, x0_mau, n_mau=2, ten="F(x)"):
    """Các bước nhập chung: n, F, x⁰."""
    import nhap_lieu as nl
    nl.buoc(1, T, "SỐ BIẾN n", *nl.GT_N_BIEN)
    n = nl.doc_so_nguyen("Số biến n", n_mau)
    bien = nl.tao_bien(n)
    nl.buoc(2, T, f"HÀM MỤC TIÊU {ten}", *nl.GT_HAM,
            f"Ví dụ: {F_mau}")
    F_bt = nl.doc_bieu_thuc(f"Hàm {ten} =", bien, F_mau if n == n_mau else None, ten=ten)
    mau = nl.la_mau(F_bt, F_mau, bien)
    nl.buoc(3, T, "ĐIỂM XUẤT PHÁT x⁰", *nl.GT_X0)
    x0 = nl.doc_vector(f"Điểm xuất phát x⁰ ({n} số)", n, x0_mau if mau else None)
    return n, bien, F_bt, x0


def nhap_va_giai():
    import nhap_lieu as nl
    n, bien, F_bt, x0 = nhap_chung(4, "4(x1-5)^2 + (x2-6)^2", "8 9")
    nl.buoc(4, 4, "SAI SỐ ε", *nl.GT_EPS,
            "Ở phương pháp Gauss-Seidel: dừng khi ‖xᵏ − x^(k−1)‖ < ε.")
    eps = nl.doc_so("Sai số ε", "1e-6", dieu_kien=lambda v: v > 0, bao_loi="cần ε > 0")
    print(f"\nBài toán:  min F(x) = {nl.dang_toan(F_bt)},  x ∈ ℝ^{n},  x⁰ = {vt(x0)},  ε = {eps:g}\n")
    gauss_seidel(nl.ham_so(F_bt, bien), x0, eps=eps)


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 8. PHƯƠNG PHÁP GAUSS-SEIDEL (TỤT THEO TRỤC TỌA ĐỘ)", vi_du_mau, nhap_va_giai, HUONG_DAN)
