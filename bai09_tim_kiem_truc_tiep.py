"""
BÀI 9. PHƯƠNG PHÁP TÌM KIẾM TRỰC TIẾP (HOOKE - JEEVES - WOOD)
TÌM CỰC TIỂU HÀM n BIẾN
(Theo slide "Quy hoạch phi tuyến 2", mục 3.2.2.2)

Xét bài toán QHPT: tìm  min F(x), x ∈ ℝⁿ  với sai số ε > 0.

Khởi tạo: Chọn lời giải xấp xỉ xuất phát x⁰ = (x⁰₁, ..., x⁰ₙ) và số gia δ > 0.

Giai đoạn 1. Tìm kiếm có nghiên cứu.
  Bước lặp k = 1, 2, 3, ...
  - u = x⁰
  - Lần lượt thay đổi u_i theo hướng e_i:  u_i := u_i ± δ,  i = 1, 2, ..., n
      + Nếu thấy hàm mục tiêu giảm thì thay u_i bằng giá trị mới.
      + x¹ = u = x⁰ + Σ αᵢeᵢ  với αᵢ ∈ {0, ±δ}.
  - Nếu x¹ = x⁰ thì việc tìm kiếm thất bại:
      + Nếu δ ≤ ε thì x* = x⁰ là lời giải xấp xỉ.
      + Ngược lại, nếu δ > ε thì thay δ := δ/2 và quay về giai đoạn 1.
  - Nếu x¹ ≠ x⁰ thì F(x¹) < F(x⁰). Chuyển sang giai đoạn 2.

Giai đoạn 2. Tìm kiếm theo mẫu.
  Thay x⁰ := x¹ + λ(x¹ − x⁰)  với  λ = argmin{ F(x¹ + λ(x¹ − x⁰)) | λ ∈ ℝ }
  (hoặc có thể chọn trước hằng số λ ∈ (0, 1)) và quay về giai đoạn 1.

Nhận xét: Giai đoạn 1 để tìm hướng giảm của hàm mục tiêu;
          Giai đoạn 2 để giảm tối đa hàm mục tiêu theo hướng đã chọn.
"""

import math
import numpy as np

F1 = (3 - math.sqrt(5)) / 2
F2 = (math.sqrt(5) - 1) / 2


def vt(x, nd=6):
    """In vector dạng (x1; x2; ...; xn) như giáo trình."""
    return "(" + "; ".join(f"{round(float(v), nd) + 0.0:g}" for v in x) + ")"


def lat_cat_vang(phi, a, b, eps=1e-10):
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


def argmin_lambda(phi, h=1.0):
    """λ = argmin{φ(λ) | λ ≥ 0} (x¹ − x⁰ là hướng giảm nên chỉ xét λ ≥ 0)."""
    if phi(h) >= phi(0.0):
        return lat_cat_vang(phi, 0.0, h)
    a, t = 0.0, h
    while phi(2 * t) < phi(t):
        a, t = t, 2 * t
    return lat_cat_vang(phi, a, 2 * t)


def tim_kiem_truc_tiep(F, x0, delta=0.5, eps=1e-3, lam_co_dinh=None, max_lap=200, in_bang=True):
    x0 = np.array(x0, dtype=float)
    n = len(x0)
    if in_bang:
        print(f"Khởi tạo: x⁰ = {vt(x0)},  δ = {delta},  F(x⁰) = {F(x0):.6f}")
    for k in range(1, max_lap + 1):
        # ===== Giai đoạn 1: tìm kiếm có nghiên cứu =====
        u = x0.copy()
        Fu = F(u)
        nhat_ky = []
        for i in range(n):
            for dau in (+1, -1):
                thu = u.copy()
                thu[i] += dau * delta
                Ft = F(thu)
                kq = "<" if Ft < Fu else "≥"
                nhat_ky.append(f"x{i + 1} = {u[i]:g}{'+' if dau > 0 else '−'}{delta:g}: "
                               f"F{vt(thu)} = {Ft:.4f} {kq} {Fu:.4f}")
                if Ft < Fu:              # hàm mục tiêu giảm → nhận giá trị mới
                    u, Fu = thu, Ft
                    break
        x1 = u
        if in_bang:
            print(f"\nBước lặp k = {k}.  Giai đoạn 1 - tìm kiếm có nghiên cứu (δ = {delta:g}):")
            for s in nhat_ky:
                print("   " + s)
        if np.allclose(x1, x0):
            # tìm kiếm thất bại
            if delta <= eps:
                if in_bang:
                    print(f"   x¹ = x⁰ và δ = {delta:g} ≤ ε ⇒ dừng.")
                    print(f"\nKết luận: x* ≈ {vt(x0)},  F* ≈ {F(x0):.6f}")
                return x0, F(x0)
            delta /= 2
            if in_bang:
                print(f"   x¹ = x⁰ (thất bại), δ > ε ⇒ δ := δ/2 = {delta:g}")
            continue
        if in_bang:
            print(f"   ⇒ x¹ = {vt(x1)},  F(x¹) = {F(x1):.6f} < F(x⁰) = {F(x0):.6f}")
        # ===== Giai đoạn 2: tìm kiếm theo mẫu =====
        d = x1 - x0
        if lam_co_dinh is None:
            lam = argmin_lambda(lambda t: F(x1 + t * d))
        else:
            lam = lam_co_dinh
        x0 = x1 + lam * d
        if in_bang:
            print(f"   Giai đoạn 2 - tìm kiếm theo mẫu: x¹ − x⁰ = {vt(d)},"
                  f"  λ = argmin F(x¹ + λ(x¹ − x⁰)) = {lam:.6f}")
            print(f"   ⇒ x⁰ := x¹ + λ(x¹ − x⁰) = {vt(x0)},  F = {F(x0):.6f}")
    print("Đạt số bước lặp tối đa.")
    return x0, F(x0)


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    print("=" * 80)
    print("VÍ DỤ 1 (trong slide). Giải bài toán Min F(x) = (x1 − 5)² + (x2 − 6)²")
    print("với xấp xỉ đầu x⁰ = (8; 9), δ = 0.5.")
    print("=" * 80)
    tim_kiem_truc_tiep(lambda x: (x[0] - 5) ** 2 + (x[1] - 6) ** 2, [8, 9], delta=0.5, eps=0.1)

    print("\n" + "=" * 80)
    print("VÍ DỤ 2. Min F(x) = (x1 − 2)⁴ + (x1 − 2x2)²,  x⁰ = (0; 3), δ = 0.5, ε = 1e-3.")
    print("(Nghiệm đúng x* = (2; 1), F* = 0)")
    print("=" * 80)
    tim_kiem_truc_tiep(lambda x: (x[0] - 2) ** 4 + (x[0] - 2 * x[1]) ** 2, [0, 3],
                       delta=0.5, eps=1e-3, in_bang=True)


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
    n, bien, F_bt, x0 = nhap_chung(5, "(x1-5)^2 + (x2-6)^2", "8 9")
    nl.buoc(4, 5, "SỐ GIA BAN ĐẦU δ",
            "δ > 0 là bước thử ở giai đoạn 1: lần lượt thử u_i := u_i ± δ theo từng trục.",
            "Lấy theo đề (slide dùng δ = 0.5). Nếu đề không cho: chọn cỡ 0.1 ... 1 so với độ lớn của x.",
            "Khi tìm kiếm thất bại, chương trình tự giảm δ := δ/2.")
    delta = nl.doc_so("Số gia ban đầu δ", 0.5, dieu_kien=lambda v: v > 0, bao_loi="cần δ > 0")
    nl.buoc(5, 5, "SAI SỐ ε",
            "Thuật toán dừng khi tìm kiếm thất bại (x¹ = x⁰) và δ ≤ ε.",
            "Thường chọn 1e-3 ... 1e-6 (phải nhỏ hơn δ).  Ví dụ: 1e-3")
    eps = nl.doc_so("Sai số ε", "1e-3", dieu_kien=lambda v: v > 0, bao_loi="cần ε > 0")
    print(f"\nBài toán:  min F(x) = {nl.dang_toan(F_bt)},  x ∈ ℝ^{n},  x⁰ = {vt(x0)},  δ = {delta:g},  ε = {eps:g}\n")
    tim_kiem_truc_tiep(nl.ham_so(F_bt, bien), x0, delta=delta, eps=eps)


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 9. PHƯƠNG PHÁP TÌM KIẾM TRỰC TIẾP (HOOKE - JEEVES)", vi_du_mau, nhap_va_giai, HUONG_DAN)
