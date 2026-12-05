"""
BÀI 11. THUẬT TOÁN NEWTON TÌM CỰC TIỂU HÀM n BIẾN
(Theo slide "Quy hoạch phi tuyến 3", mục 3.2.3.2)

Xét bài toán QHPT: tìm min F(x), x ∈ ℝⁿ.  Giả sử F(x) khả vi cấp 2.
Khai triển Taylor bậc hai tại xᵏ ta được hàm
     F_k(x) = F(xᵏ) + ⟨∇F(xᵏ), x − xᵏ⟩ + ½⟨H(xᵏ)(x − xᵏ), x − xᵏ⟩ ,
với H(xᵏ) là ma trận Hessian của F tại xᵏ; F_k là xấp xỉ bậc hai của F
trong lân cận xᵏ.
Tìm uᵏ sao cho F_k(uᵏ) = min F_k(x) và đặt x^{k+1} = xᵏ + λ_k(uᵏ − xᵏ).
Chọn λ_k = 1 thì x^{k+1} = uᵏ, tức  F_k(x^{k+1}) = min F_k(x)        (3.7)
Suy ra x^{k+1} là nghiệm của phương trình
     ∇F_k(x) = ∇F(xᵏ) + H(xᵏ)(x − xᵏ) = 0 .
Nếu H(xᵏ) không suy biến thì

     (3.8)    x^{k+1} = xᵏ − [H(xᵏ)]⁻¹ ∇F(xᵏ) ,   k = 0, 1, 2, ...

Định lý 3.2: nếu H(x) liên tục Lipschitz, xác định dương và x⁰ đủ gần x*
thì {xᵏ} hội tụ tới x* với tốc độ cấp hai:
     ‖x^{k+1} − x*‖ ≤ C‖xᵏ − x*‖²,  ∀k ≥ k₀.
Điều kiện dừng: ‖∇F(xᵏ)‖ < ε.
(Trong chương trình, thay vì tính ma trận nghịch đảo, ta giải hệ tuyến tính
 H(xᵏ)·pᵏ = −∇F(xᵏ) rồi đặt x^{k+1} = xᵏ + pᵏ — kết quả tương đương (3.8).)
"""

import numpy as np
import sympy as sp
from nhap_lieu import dang_toan


def vt(x, nd=8):
    return "(" + "; ".join(f"{round(float(v), nd) + 0.0:g}" for v in x) + ")"


def chuan_bi(F_expr, bien):
    grad = [sp.diff(F_expr, v) for v in bien]
    H = sp.hessian(F_expr, bien)
    print("F(x)  =", dang_toan(F_expr))
    print("∇F(x) = (" + ";  ".join(dang_toan(sp.expand(g)) for g in grad) + ")")
    print("H(x)  = [" + ";  ".join("[" + ", ".join(dang_toan(sp.expand(h)) for h in H.row(i)) + "]" for i in range(H.rows)) + "]")
    F = sp.lambdify([bien], F_expr, "numpy")
    dF = sp.lambdify([bien], grad, "numpy")
    d2F = sp.lambdify([bien], H, "numpy")
    return (lambda x: float(F(x))), (lambda x: np.array(dF(x), dtype=float)), \
           (lambda x: np.array(d2F(x), dtype=float))


def newton(F, dF, d2F, x0, eps=1e-8, max_lap=50, x_sao=None):
    x = np.array(x0, dtype=float)
    print(f"\n{'k':>3} {'xᵏ':>34} {'F(xᵏ)':>16} {'‖∇F(xᵏ)‖':>11}"
          + (f" {'‖xᵏ−x*‖':>11} {'‖x^(k+1)−x*‖/‖xᵏ−x*‖²':>24}" if x_sao is not None else ""))
    sai_so_truoc = None
    for k in range(max_lap + 1):
        g = dF(x)
        ng = np.linalg.norm(g)
        dong = f"{k:>3} {vt(x):>34} {F(x):>16.10f} {ng:>11.2e}"
        if x_sao is not None:
            ss = np.linalg.norm(x - x_sao)
            ty_so = f"{ss / sai_so_truoc ** 2:>24.4f}" if sai_so_truoc not in (None, 0) and ss > 1e-12 else ""
            dong += f" {ss:>11.2e} {ty_so}"
            sai_so_truoc = ss
        print(dong)
        if ng < eps:
            print(f"‖∇F(xᵏ)‖ < ε = {eps} ⇒ dừng sau {k} bước lặp.")
            print(f"Kết luận: x* ≈ {vt(x)},  F* ≈ {F(x):.10f}")
            return x, F(x)
        H = d2F(x)
        if abs(np.linalg.det(H)) < 1e-14:
            print("H(xᵏ) suy biến ⇒ không áp dụng được công thức (3.8).")
            return x, F(x)
        p = np.linalg.solve(H, -g)          # pᵏ = −[H(xᵏ)]⁻¹∇F(xᵏ)
        x = x + p                           # x^{k+1} = xᵏ + pᵏ
    print("Đạt số bước lặp tối đa.")
    return x, F(x)


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    x1, x2 = sp.symbols("x1 x2")

    print("=" * 100)
    print("VÍ DỤ 1 (trong slide). Giải bài toán Min F(x) = (x1 − 5)² + 4(x2 − 6)²,  x⁰ = (8; 9)")
    print("=" * 100)
    F, dF, d2F = chuan_bi((x1 - 5) ** 2 + 4 * (x2 - 6) ** 2, [x1, x2])
    newton(F, dF, d2F, [8, 9])
    print("Nhận xét: F là hàm toàn phương nên F_k ≡ F, phương pháp Newton cho nghiệm đúng sau 1 bước.")

    print("\n" + "=" * 100)
    print("VÍ DỤ 2. Hàm Rosenbrock  Min F(x) = 100(x2 − x1²)² + (1 − x1)²,  x⁰ = (−1.2; 1)")
    print("Nghiệm đúng x* = (1; 1), F* = 0. Cột cuối minh họa tốc độ hội tụ cấp hai (tỷ số bị chặn).")
    print("=" * 100)
    F, dF, d2F = chuan_bi(100 * (x2 - x1 ** 2) ** 2 + (1 - x1) ** 2, [x1, x2])
    newton(F, dF, d2F, [-1.2, 1], eps=1e-10, x_sao=np.array([1.0, 1.0]))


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
    n, bien, F_bt, x0 = nhap_chung(4, "100(x2 - x1^2)^2 + (1 - x1)^2", "-1.2 1")
    nl.buoc(4, 4, "SAI SỐ ε", *nl.GT_EPS,
            "Ở phương pháp Newton: dừng khi ‖∇F(xᵏ)‖ < ε. Newton hội tụ nhanh nên có thể chọn 1e-8.")
    eps = nl.doc_so("Sai số ε", "1e-8", dieu_kien=lambda v: v > 0, bao_loi="cần ε > 0")
    print(f"\nBài toán:  min F(x) = {nl.dang_toan(F_bt)},  x⁰ = {vt(x0)},  ε = {eps:g}")
    F, dF, d2F = chuan_bi(F_bt, bien)
    newton(F, dF, d2F, x0, eps=eps)


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 11. THUẬT TOÁN NEWTON TÌM CỰC TIỂU HÀM n BIẾN", vi_du_mau, nhap_va_giai, HUONG_DAN)
