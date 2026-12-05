"""
BÀI 10. THUẬT TOÁN GRADIENT VÀ GRADIENT QUÁN TÍNH TÌM CỰC TIỂU HÀM n BIẾN
(Theo slide "Quy hoạch phi tuyến 3", mục 3.2.3.1)

Xét bài toán QHPT: tìm min F(x), x ∈ ℝⁿ, F khả vi.
Nếu x* là điểm cực trị thì ∇F(x*) = 0 (3.5). Ta xây dựng dãy {xᵏ} → x*:
        x^{k+1} = xᵏ + λ_k·ηᵏ ,  ηᵏ: hướng di chuyển,  λ_k > 0: độ dài bước.
Để F(xᵏ) giảm dần cần ⟨∇F(xᵏ), ηᵏ⟩ < 0; chọn ηᵏ = −∇F(xᵏ), do đó

  (3.6)   x^{k+1} = xᵏ − λ_k·∇F(xᵏ),   k = 1, 2, 3, ...
  Dạng tọa độ:  x_i^{k+1} = x_i^k − λ_k·∂F(xᵏ)/∂x_i ,  i = 1..n.

Chọn λ_k theo một trong 2 phương pháp:
  Phương pháp 1.  λ_k = argmin{ F(xᵏ − λ∇F(xᵏ)) | λ ≥ 0 }.
  Phương pháp 2 (Armijo).
     Bước 0. Chọn trước số λ > 0 và θ ∈ (0, 1).
     Bước 1. Tính x̄ = xᵏ − λ∇F(xᵏ).
     Bước 2. Nếu F(x̄) ≤ F(xᵏ) − θ·λ·‖∇F(xᵏ)‖² thì chọn λ_k = λ;
             nếu trái lại thì đặt λ := λ/2 và quay lại Bước 1.
Điều kiện dừng: ‖∇F(xᵏ)‖ < ε.

THUẬT TOÁN GRADIENT QUÁN TÍNH (inertial / accelerated gradient descent):
     x⁰ = x⁻¹
     yᵏ = xᵏ + β_k(xᵏ − x^{k−1})
     x^{k+1} = yᵏ − (1/L)·∇F(yᵏ)
  với L là hằng số Lipschitz của ∇F.
  + F lồi:        θ₁ = 1,  θ_{k+1} = (θ_k·√(θ_k² + 4) − θ_k²)/2,
                  β_{k+1} = θ_k(1 − θ_k)/(θ_k² + θ_{k+1}).
     Khi đó F(x^{k+1}) − F(x*) ≤ 4/(k+2)²·[F(x⁰) − F(x*) + L/2·‖x⁰ − x*‖²].
  + F μ-lồi mạnh:  β_k = (√L − √μ)/(√L + √μ)  (hằng số), tốc độ (1 − √(μ/L))^{k+1}.
"""

import math
import numpy as np
import sympy as sp
from nhap_lieu import dang_toan

F1 = (3 - math.sqrt(5)) / 2
F2 = (math.sqrt(5) - 1) / 2


def vt(x, nd=6):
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
    """λ = argmin{φ(λ) | λ ≥ 0}"""
    while phi(h) >= phi(0.0) and h > 1e-12:
        h /= 2
    a, t = 0.0, h
    while phi(2 * t) < phi(t):
        a, t = t, 2 * t
    return lat_cat_vang(phi, a, 2 * t)


def chuan_bi(F_expr, bien):
    """Tính ∇F bằng sympy và chuyển thành hàm số."""
    grad = [sp.diff(F_expr, v) for v in bien]
    print("F(x)  =", dang_toan(F_expr))
    print("∇F(x) = (" + ";  ".join(dang_toan(sp.expand(g)) for g in grad) + ")")
    F = sp.lambdify([bien], F_expr, "numpy")
    dF = sp.lambdify([bien], grad, "numpy")
    return (lambda x: float(F(x))), (lambda x: np.array(dF(x), dtype=float))


def gradient(F, dF, x0, phuong_phap=1, lam0=1.0, theta=0.5, eps=1e-6, max_lap=500, in_bang=True):
    x = np.array(x0, dtype=float)
    ten = "Phương pháp 1 (λ_k = argmin)" if phuong_phap == 1 else f"Phương pháp 2 (Armijo, λ = {lam0}, θ = {theta})"
    if in_bang:
        print(f"\n--- Thuật toán Gradient - {ten} ---")
        print(f"{'k':>4} {'xᵏ':>28} {'F(xᵏ)':>14} {'∇F(xᵏ)':>28} {'‖∇F(xᵏ)‖':>11} {'λ_k':>10}")
    for k in range(max_lap + 1):
        g = dF(x)
        ng = np.linalg.norm(g)
        if ng < eps:
            if in_bang:
                print(f"{k:>4} {vt(x):>28} {F(x):>14.8f} {vt(g, 4):>28} {ng:>11.2e}")
                print(f"‖∇F(xᵏ)‖ < ε = {eps} ⇒ dừng sau {k} bước lặp. x* ≈ {vt(x)}, F* ≈ {F(x):.8f}")
            return x, F(x), k
        if phuong_phap == 1:
            lam = argmin_lambda(lambda t: F(x - t * g))
        else:
            lam = lam0                                # Bước 0
            while True:
                x_ngang = x - lam * g                 # Bước 1
                if F(x_ngang) <= F(x) - theta * lam * ng ** 2:   # Bước 2
                    break
                lam /= 2
        if in_bang and (k < 15 or k % 50 == 0):
            print(f"{k:>4} {vt(x):>28} {F(x):>14.8f} {vt(g, 4):>28} {ng:>11.2e} {lam:>10.6f}")
        x = x - lam * g                               # x^{k+1} = xᵏ − λ_k∇F(xᵏ)
    print("Đạt số bước lặp tối đa.")
    return x, F(x), max_lap


def gradient_quan_tinh(F, dF, x0, L, mu=None, eps=1e-6, max_lap=1000, in_bang=True):
    x_truoc = np.array(x0, dtype=float)   # x⁻¹ = x⁰
    x = x_truoc.copy()
    ten = "F lồi (dãy θ_k)" if mu is None else f"F μ-lồi mạnh (μ = {mu:.4f})"
    if in_bang:
        print(f"\n--- Thuật toán Gradient quán tính - {ten}, L = {L:.4f} ---")
        print(f"{'k':>4} {'β_k':>9} {'yᵏ':>26} {'x^(k+1)':>26} {'F(x^(k+1))':>14} {'‖∇F‖':>10}")
    theta, beta = 1.0, 0.0
    if mu is not None:
        beta_hs = (math.sqrt(L) - math.sqrt(mu)) / (math.sqrt(L) + math.sqrt(mu))
    for k in range(max_lap):
        if mu is not None:
            beta = beta_hs if k > 0 else 0.0
        y = x + beta * (x - x_truoc)                  # yᵏ = xᵏ + β_k(xᵏ − x^{k−1})
        x_moi = y - dF(y) / L                         # x^{k+1} = yᵏ − (1/L)∇F(yᵏ)
        ng = np.linalg.norm(dF(x_moi))
        if in_bang and (k < 15 or k % 20 == 0):
            print(f"{k:>4} {beta:>9.5f} {vt(y):>26} {vt(x_moi):>26} {F(x_moi):>14.8f} {ng:>10.2e}")
        x_truoc, x = x, x_moi
        if mu is None:                                # cập nhật θ_{k+1}, β_{k+1}
            theta_moi = (theta * math.sqrt(theta ** 2 + 4) - theta ** 2) / 2
            beta = theta * (1 - theta) / (theta ** 2 + theta_moi)
            theta = theta_moi
        if ng < eps:
            if in_bang:
                print(f"‖∇F(x^(k+1))‖ < ε ⇒ dừng sau {k + 1} bước lặp. x* ≈ {vt(x)}, F* ≈ {F(x):.8f}")
            return x, F(x), k + 1
    print("Đạt số bước lặp tối đa.")
    return x, F(x), max_lap


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    x1, x2 = sp.symbols("x1 x2")

    print("=" * 100)
    print("VÍ DỤ 1 (trong slide). Giải bài toán Min F(x) = (x1 − 5)² + 4(x2 − 6)²,  x⁰ = (8; 9)")
    print("=" * 100)
    F, dF = chuan_bi((x1 - 5) ** 2 + 4 * (x2 - 6) ** 2, [x1, x2])
    gradient(F, dF, [8, 9], phuong_phap=1)
    gradient(F, dF, [8, 9], phuong_phap=2, lam0=1.0, theta=0.5)

    print("\n" + "=" * 100)
    print("VÍ DỤ 2 (trong slide). Dùng thuật toán Gradient quán tính giải")
    print("   Min { f(x1, x2) = 2x1² + x2² + x1x2 − x1 − x2 },   x⁰ = (1; 1)")
    print("=" * 100)
    f_expr = 2 * x1 ** 2 + x2 ** 2 + x1 * x2 - x1 - x2
    F, dF = chuan_bi(f_expr, [x1, x2])
    H = np.array(sp.hessian(f_expr, [x1, x2]), dtype=float)
    ev = np.linalg.eigvalsh(H)
    mu, L = ev.min(), ev.max()
    print(f"Ma trận Hessian H = {H.tolist()}, các giá trị riêng: μ = {mu:.4f}, L = {L:.4f}")
    print("⇒ ∇f Lipschitz với hệ số L = λ_max(H);  f là μ-lồi mạnh với μ = λ_min(H).")
    print("Nghiệm đúng: ∇f = 0 ⇔ 4x1 + x2 = 1, x1 + 2x2 = 1 ⇔ x* = (1/7; 3/7), f* = −2/7 ≈ -0.285714")
    _, _, k1 = gradient_quan_tinh(F, dF, [1, 1], L)
    _, _, k2 = gradient_quan_tinh(F, dF, [1, 1], L, mu=mu)
    # so sánh với gradient thường bước 1/L
    x = np.array([1.0, 1.0])
    k3 = 0
    while np.linalg.norm(dF(x)) >= 1e-6:
        x = x - dF(x) / L
        k3 += 1
    print(f"\nSo sánh số bước lặp (ε = 1e-6): Gradient thường bước 1/L: {k3};  "
          f"Gradient quán tính (lồi): {k1};  Gradient quán tính (lồi mạnh): {k2}.")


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
    T = 6
    n, bien, F_bt, x0 = nhap_chung(T, "2x1^2 + x2^2 + x1x2 - x1 - x2", "1 1")
    nl.buoc(4, T, "SAI SỐ ε", *nl.GT_EPS, "Ở phương pháp Gradient: dừng khi ‖∇F(xᵏ)‖ < ε.")
    eps = nl.doc_so("Sai số ε", "1e-6", dieu_kien=lambda v: v > 0, bao_loi="cần ε > 0")
    nl.buoc(5, T, "CHỌN THUẬT TOÁN",
            "1, 2: Gradient x^(k+1) = xᵏ − λ_k∇F(xᵏ), khác nhau ở cách chọn độ dài bước λ_k:",
            "      1 = tìm chính xác λ_k = argmin F(xᵏ − λ∇F(xᵏ));  2 = quy tắc Armijo (chia đôi λ).",
            "3, 4: Gradient quán tính yᵏ = xᵏ + β_k(xᵏ − x^(k−1)), x^(k+1) = yᵏ − (1/L)∇F(yᵏ):",
            "      3 = F lồi (β_k theo dãy θ_k);  4 = F μ-lồi mạnh (β hằng số).",
            "Đề hỏi 'Gradient' ⇒ chọn 1 hoặc 2;  đề hỏi 'Gradient quán tính' ⇒ chọn 3 hoặc 4;  5 = chạy cả 4.")
    ch = nl.chon("Lựa chọn", ["Gradient - Phương pháp 1: λ_k = argmin F(xᵏ − λ∇F(xᵏ))",
                              "Gradient - Phương pháp 2: Armijo",
                              "Gradient quán tính (F lồi, dãy θ_k)",
                              "Gradient quán tính (F μ-lồi mạnh, β hằng số)",
                              "Chạy cả 4 để so sánh"], "5")
    print(f"\nBài toán:  min F(x) = {nl.dang_toan(F_bt)},  x⁰ = {vt(x0)},  ε = {eps:g}")
    F, dF = chuan_bi(F_bt, bien)
    lam0, theta, L, mu = 1.0, 0.5, None, None
    if ch in (2, 3, 4, 5):
        nl.buoc(6, T, "THAM SỐ CỦA THUẬT TOÁN",
                "Armijo:  λ > 0 là bước thử ban đầu (thường 1); θ ∈ (0, 1) (thường 0.5).",
                "         Nhận λ_k = λ nếu F(xᵏ − λ∇F) ≤ F(xᵏ) − θ·λ·‖∇F(xᵏ)‖², ngược lại λ := λ/2.",
                "Quán tính:  L = hằng số Lipschitz của ∇F, μ = hằng số lồi mạnh.",
                "         Với F bậc hai: ∇²F = H là ma trận hằng ⇒ L = λ_max(H), μ = λ_min(H)",
                "         (chương trình tính sẵn giá trị riêng của H(x⁰) làm gợi ý - nhấn Enter để dùng).")
    if ch in (2, 5):
        lam0 = nl.doc_so("Armijo - bước ban đầu λ", 1, dieu_kien=lambda v: v > 0, bao_loi="cần λ > 0")
        theta = nl.doc_so("Armijo - hằng số θ ∈ (0, 1)", 0.5, dieu_kien=lambda v: 0 < v < 1, bao_loi="cần 0 < θ < 1")
    if ch in (3, 4, 5):
        H = np.array(sp.hessian(F_bt, bien).subs(dict(zip(bien, x0))), dtype=float)
        ev = np.linalg.eigvalsh(H)
        print(f"   Hessian tại x⁰: H(x⁰) = {H.tolist()},  λ_min = {ev.min():.4f},  λ_max = {ev.max():.4f}")
        L = nl.doc_so("Hằng số Lipschitz L", f"{ev.max():.6g}", dieu_kien=lambda v: v > 0, bao_loi="cần L > 0")
        if ch in (4, 5):
            mu = nl.doc_so("Hằng số lồi mạnh μ (0 < μ ≤ L)", f"{max(ev.min(), 1e-12):.6g}",
                           dieu_kien=lambda v: 0 < v <= L, bao_loi="cần 0 < μ ≤ L")
    if ch in (1, 5):
        gradient(F, dF, x0, phuong_phap=1, eps=eps)
    if ch in (2, 5):
        gradient(F, dF, x0, phuong_phap=2, lam0=lam0, theta=theta, eps=eps)
    if ch in (3, 5):
        gradient_quan_tinh(F, dF, x0, L, eps=eps)
    if ch in (4, 5):
        gradient_quan_tinh(F, dF, x0, L, mu=mu, eps=eps)


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 10. THUẬT TOÁN GRADIENT VÀ GRADIENT QUÁN TÍNH", vi_du_mau, nhap_va_giai, HUONG_DAN)
