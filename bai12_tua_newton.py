"""
BÀI 12. THUẬT TOÁN TỰA NEWTON (DAVIDON - FLETCHER - POWELL, DFP)
TÌM CỰC TIỂU HÀM n BIẾN
(Theo slide "Quy hoạch phi tuyến 3", mục 3.2.3.4)

Phương pháp Newton cần hướng pᵏ = −[∇²f(xᵏ)]⁻¹∇f(xᵏ): phải tính ma trận
nghịch đảo, và nếu ∇²f(xᵏ) không xác định dương thì pᵏ không là hướng giảm.
Chiến lược tựa Newton: tại mỗi bước dùng hướng
        dᵏ = −H_k ∇f(xᵏ),
với H_k đối xứng xác định dương, H_{k+1} tính truy hồi theo H_k, ∇f(xᵏ),
∇f(x^{k+1}).

Thuật toán tựa Newton DFP
Bước khởi tạo. Chọn ε > 0, x¹ ∈ ℝⁿ với ∇f(x¹) ≠ 0. Chọn H₁ là ma trận đối
               xứng xác định dương (thường H₁ = I).
Bước lặp thứ k (k = 1, 2, ...):
  • Tính t_k = argmin{ f(xᵏ + t·dᵏ) : t ≥ 0 },  với dᵏ = −H_k∇f(xᵏ);
  • Tính x^{k+1} = xᵏ + t_k·dᵏ;  vᵏ = x^{k+1} − xᵏ  và ∇f(x^{k+1});
  • Nếu ‖∇f(x^{k+1})‖ < ε thì Stop, x^{k+1} là nghiệm xấp xỉ. Ngược lại
  • Tính uᵏ = ∇f(x^{k+1}) − ∇f(xᵏ) và
        H_{k+1} = H_k + vᵏ(vᵏ)ᵀ/⟨uᵏ, vᵏ⟩ − (H_k uᵏ)(H_k uᵏ)ᵀ/⟨uᵏ, H_k uᵏ⟩ .
    Đặt k = k + 1 và quay về Bước lặp thứ k.
"""

import math
import numpy as np
import sympy as sp
from nhap_lieu import dang_toan

F1 = (3 - math.sqrt(5)) / 2
F2 = (math.sqrt(5) - 1) / 2
np.set_printoptions(precision=5, suppress=True)


def vt(x, nd=6):
    return "(" + "; ".join(f"{round(float(v), nd) + 0.0:g}" for v in x) + ")"


def lat_cat_vang(phi, a, b, eps=1e-12):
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


def argmin_t(phi, h=1.0):
    """t = argmin{φ(t) | t ≥ 0}"""
    while phi(h) >= phi(0.0) and h > 1e-12:
        h /= 2
    a, t = 0.0, h
    while phi(2 * t) < phi(t):
        a, t = t, 2 * t
    return lat_cat_vang(phi, a, 2 * t)


def chuan_bi(f_expr, bien):
    grad = [sp.diff(f_expr, v) for v in bien]
    print("f(x)  =", dang_toan(f_expr))
    print("∇f(x) = (" + ";  ".join(dang_toan(sp.expand(g)) for g in grad) + ")")
    f = sp.lambdify([bien], f_expr, "numpy")
    df = sp.lambdify([bien], grad, "numpy")
    return (lambda x: float(f(x))), (lambda x: np.array(df(x), dtype=float))


def dfp(f, df, x1, H1=None, eps=1e-6, max_lap=100, in_ma_tran=True):
    # ---- Bước khởi tạo ----
    x = np.array(x1, dtype=float)
    n = len(x)
    H = np.eye(n) if H1 is None else np.array(H1, dtype=float)
    g = df(x)
    print(f"\nBước khởi tạo: x¹ = {vt(x)}, ∇f(x¹) = {vt(g)}, H₁ = I")
    for k in range(1, max_lap + 1):
        d = -H @ g                                     # dᵏ = −H_k∇f(xᵏ)
        t = argmin_t(lambda s: f(x + s * d))           # t_k = argmin f(xᵏ + t dᵏ)
        x_moi = x + t * d                              # x^{k+1} = xᵏ + t_k dᵏ
        v = x_moi - x                                  # vᵏ
        g_moi = df(x_moi)                              # ∇f(x^{k+1})
        print(f"\nBước lặp k = {k}:")
        print(f"   d^{k} = −H_{k}∇f(x^{k}) = {vt(d)}")
        print(f"   t_{k} = argmin f(x^{k} + t d^{k}) = {t:.6f}")
        print(f"   x^{k + 1} = {vt(x_moi)},  f(x^{k + 1}) = {f(x_moi):.8f},  "
              f"‖∇f(x^{k + 1})‖ = {np.linalg.norm(g_moi):.2e}")
        if np.linalg.norm(g_moi) < eps:
            print(f"\n‖∇f(x^{k + 1})‖ < ε = {eps} ⇒ Stop.")
            print(f"Kết luận: x* ≈ {vt(x_moi)},  f* ≈ {f(x_moi):.8f}")
            return x_moi, f(x_moi)
        u = g_moi - g                                  # uᵏ = ∇f(x^{k+1}) − ∇f(xᵏ)
        Hu = H @ u
        H = H + np.outer(v, v) / (u @ v) - np.outer(Hu, Hu) / (u @ Hu)
        if in_ma_tran:
            print(f"   u^{k} = {vt(u)},  v^{k} = {vt(v)}")
            print(f"   H_{k + 1} =\n" + "\n".join("        " + str(r) for r in H))
        x, g = x_moi, g_moi
    print("Đạt số bước lặp tối đa.")
    return x, f(x)


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    print("=" * 90)
    print("VÍ DỤ 1 (trong slide). Giải bài toán min f(x) = ½xᵀAx − bᵀx")
    print("   với A = diag(1, 5, 25),  b = (−1; −1; −1),  x¹ = (0; 0; 0)")
    print("   Nghiệm đúng: x* = A⁻¹b = (−1; −0.2; −0.04),  f* = −½bᵀA⁻¹b = −0.62")
    print("=" * 90)
    A = np.diag([1.0, 5.0, 25.0])
    b = np.array([-1.0, -1.0, -1.0])
    f = lambda x: 0.5 * x @ A @ x - b @ x
    df = lambda x: A @ x - b
    print("f(x) = ½(x1² + 5x2² + 25x3²) + x1 + x2 + x3,   ∇f(x) = Ax − b")
    dfp(f, df, [0, 0, 0])
    print("Nhận xét: với hàm toàn phương n biến và tìm kiếm chính xác theo tia, DFP hội tụ sau ≤ n bước.")

    print("\n" + "=" * 90)
    print("VÍ DỤ 2. Hàm Rosenbrock f(x) = 100(x2 − x1²)² + (1 − x1)²,  x¹ = (−1.2; 1)")
    print("=" * 90)
    x1_, x2_ = sp.symbols("x1 x2")
    f, df = chuan_bi(100 * (x2_ - x1_ ** 2) ** 2 + (1 - x1_) ** 2, [x1_, x2_])
    dfp(f, df, [-1.2, 1], eps=1e-6, in_ma_tran=False)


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
    n, bien, F_bt, x0 = nhap_chung(5, "1/2(x1^2 + 5x2^2 + 25x3^2) + x1 + x2 + x3", "0 0 0", n_mau=3, ten="f(x)")
    nl.buoc(4, 5, "SAI SỐ ε", *nl.GT_EPS, "Ở DFP: dừng khi ‖∇f(x^(k+1))‖ < ε.  Ma trận ban đầu H₁ = I (ma trận đơn vị).",
            "Lưu ý: đề dạng f = ½xᵀAx − bᵀx thì khai triển ra, ví dụ A = diag(1,5,25), b = (−1,−1,−1)",
            "⇒ f = 1/2(x1^2 + 5x2^2 + 25x3^2) + x1 + x2 + x3.")
    eps = nl.doc_so("Sai số ε", "1e-6", dieu_kien=lambda v: v > 0, bao_loi="cần ε > 0")
    nl.buoc(5, 5, "IN MA TRẬN H_k",
            "c = in ma trận H_k (cập nhật theo công thức DFP) ở mỗi bước - nên chọn khi làm bài tay;",
            "k = chỉ in xᵏ, t_k, f(xᵏ) cho gọn.")
    in_H = nl.hoi_co_khong("In các ma trận H_k ở mỗi bước?", "c")
    print(f"\nBài toán:  min f(x) = {nl.dang_toan(F_bt)},  x¹ = {vt(x0)},  H₁ = I,  ε = {eps:g}")
    f, df = chuan_bi(F_bt, bien)
    if np.linalg.norm(df(np.array(x0, dtype=float))) == 0:
        print("∇f(x¹) = 0 ⇒ x¹ đã là điểm dừng, chọn điểm xuất phát khác.")
        return
    dfp(f, df, x0, eps=eps, in_ma_tran=in_H)


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 12. THUẬT TOÁN TỰA NEWTON (DFP)", vi_du_mau, nhap_va_giai, HUONG_DAN)
