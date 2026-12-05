"""
BÀI 16. THUẬT TOÁN NEWTON GIẢI QUY HOẠCH LỒI VỚI RÀNG BUỘC TUYẾN TÍNH
        (a) điểm xuất phát chấp nhận được  — Thuật toán 4.2.1
        (b) điểm xuất phát bất kỳ          — Thuật toán 4.2.2 + 4.2.3
(Theo slide "Quy hoạch lồi 2 - PP Newton", mục 4.2.3)

Bài toán:   minimize f(x)   subject to  Ax = b                    (4.2.2)
f lồi, khả vi liên tục đến cấp hai, A = (a_ij)_{m×n}, rank(A) = m.
Hệ KKT:     ∇f(x) + Aᵀλ = 0,   Ax = b                             (4.2.3)

(a) Thay ∇f(x^{k+1}) ≈ ∇f(xᵏ) + ∇²f(xᵏ)dᵏ và đòi hỏi Adᵏ = 0 (giữ chấp nhận được):
        ∇²f(xᵏ)dᵏ + Aᵀλ^{k+1} = −∇f(xᵏ),   Adᵏ = 0                  (4.2.6)
    Đặt gᵏ = ∇f(xᵏ), Hᵏ = ∇²f(xᵏ), nghiệm của (4.2.6) là              (4.2.7)
        λ^{k+1} = −(A(Hᵏ)⁻¹Aᵀ)⁻¹ A(Hᵏ)⁻¹gᵏ
        dᵏ      = −(Hᵏ)⁻¹(Aᵀλ^{k+1} + gᵏ)

  Thuật toán 4.2.1
  Bước khởi tạo. Chọn x⁰ ∈ dom f sao cho Ax⁰ = b. Chọn ε > 0, k = 0.
  Bước lặp thứ k:
   • Tính λ^{k+1}, dᵏ theo (4.2.7);
   • Tính t_k = argmin{ f(xᵏ + t dᵏ) : t ≥ 0 };
   • Tính x^{k+1} = xᵏ + t_k dᵏ và g^{k+1} = ∇f(x^{k+1});
   • Nếu ‖∇f(x^{k+1}) + Aᵀλ^{k+1}‖ < ε thì Stop, x^{k+1} là nghiệm ε-xấp xỉ.
     Ngược lại thay k = k + 1 và quay về bước lặp thứ k.

(b) Khi xᵏ chưa chấp nhận được, đòi hỏi Adᵏ = b − Axᵏ. Đặt λ^{k+1} = λᵏ + δᵏ:
        Hᵏdᵏ + Aᵀδᵏ = −(gᵏ + Aᵀλᵏ) = −r_dᵏ ,   Adᵏ = −(Axᵏ − b) = −r_pᵏ   (4.2.9)
    r_dᵏ: phần dư đối ngẫu, r_pᵏ: phần dư gốc, r(xᵏ, λᵏ) = (r_dᵏ, r_pᵏ).
        δᵏ = −(A(Hᵏ)⁻¹Aᵀ)⁻¹ (A(Hᵏ)⁻¹r_dᵏ − r_pᵏ)                         (4.2.11)
        dᵏ = −(Hᵏ)⁻¹(Aᵀδᵏ + r_dᵏ)                                        (4.2.10)

  Thuật toán 4.2.2 (độ dài bước t_k làm giảm ‖r(xᵏ + tdᵏ, λᵏ + tδᵏ)‖)
   Chọn ρ ∈ (0; 0.5) và dãy α_m = αᵐ giảm ngặt (α = 0.5; ta bắt đầu từ m = 0
   để giữ bước Newton đầy đủ t = 1).
   Lặp m = 0, 1, 2, ...: nếu ‖r(xᵏ + α_m dᵏ, λᵏ + α_m δᵏ)‖ ≤ (1 − ρα_m)‖r(xᵏ, λᵏ)‖
   thì Stop, t_k = α_m.

  Thuật toán 4.2.3
  Bước khởi tạo. Chọn x⁰ ∈ dom f, λ⁰ ∈ ℝᵐ, ρ, {α_m}, ε > 0, k = 0.
  Bước lặp thứ k:
   • Bước 1. Tính Hᵏ, gᵏ. Nếu ‖r(xᵏ, λᵏ)‖ = ‖(gᵏ + Aᵀλᵏ, Axᵏ − b)‖ ≤ ε thì Stop.
   • Bước 2. Tính dᵏ, δᵏ theo (4.2.10), (4.2.11).
   • Bước 3. Tính t_k bằng Thuật toán 4.2.2.
   • Bước 4. x^{k+1} = xᵏ + t_k dᵏ, λ^{k+1} = λᵏ + t_k δᵏ; quay về bước lặp thứ k.
"""

import math
import numpy as np
import sympy as sp
from nhap_lieu import dang_toan


def vt(x, nd=6):
    return "(" + "; ".join(f"{round(float(v), nd) + 0.0:g}" for v in x) + ")"


def argmin_t(dphi, mien_t):
    """t = argmin{φ(t) = f(xᵏ + t dᵏ) : t ≥ 0}.
    Vì f lồi nên t_k là nghiệm của φ'(t) = ⟨∇f(xᵏ + t dᵏ), dᵏ⟩ = 0; tìm bằng
    phương pháp chia đôi trên φ' (chính xác hơn so sánh giá trị hàm).
    mien_t(t) = True nếu xᵏ + t dᵏ ∈ dom f."""
    if dphi(0.0) >= 0:
        return 0.0
    a, b = 0.0, 1.0
    while mien_t(b) and dphi(b) < 0:          # tìm b với φ'(b) ≥ 0 (hoặc ra ngoài miền)
        a, b = b, 2 * b
    for _ in range(200):
        t = (a + b) / 2
        if mien_t(t) and dphi(t) < 0:
            a = t
        else:
            b = t
        if b - a < 1e-15 * max(1.0, b):
            break
    return (a + b) / 2


def chuan_bi(f_expr, bien, mien=None):
    """Tính f, ∇f, ∇²f bằng sympy. mien(x) trả về True nếu x ∈ dom f."""
    g = [sp.diff(f_expr, v) for v in bien]
    H = sp.hessian(f_expr, bien)
    print("f(x)    =", dang_toan(f_expr))
    print("∇f(x)   = (" + ";  ".join(dang_toan(t) for t in g) + ")")
    print("∇²f(x)  = [" + ";  ".join("[" + ", ".join(dang_toan(h) for h in H.row(i)) + "]" for i in range(H.rows)) + "]")
    ff = sp.lambdify([bien], f_expr, "numpy")
    gf = sp.lambdify([bien], g, "numpy")
    Hf = sp.lambdify([bien], H, "numpy")
    mien = mien or (lambda x: True)
    f = lambda x: float(ff(x)) if mien(x) else math.inf
    return f, (lambda x: np.array(gf(x), dtype=float)), (lambda x: np.array(Hf(x), dtype=float)), mien


# ---------------------------------------------------------------------------
# (a) THUẬT TOÁN 4.2.1 - điểm xuất phát chấp nhận được
# ---------------------------------------------------------------------------
def newton_chap_nhan_duoc(f, df, d2f, mien, A, b, x0, eps=1e-6, max_lap=50, in_bang=True):
    A = np.atleast_2d(np.array(A, dtype=float))
    b = np.atleast_1d(np.array(b, dtype=float))
    x = np.array(x0, dtype=float)
    if np.linalg.norm(A @ x - b) > 1e-9:
        raise ValueError("x⁰ không thỏa mãn Ax⁰ = b.")
    if in_bang:
        print(f"Bước khởi tạo: x⁰ = {vt(x)},  Ax⁰ − b = {vt(A @ x - b)}  (chấp nhận được)")
        print(f"\n{'k':>3} {'xᵏ':>36} {'f(xᵏ)':>14} {'λ^(k+1)':>14} {'t_k':>10} {'‖∇f + Aᵀλ‖':>12}")
    for k in range(max_lap):
        g, H = df(x), d2f(x)
        Hi_At = np.linalg.solve(H, A.T)                          # (Hᵏ)⁻¹Aᵀ
        Hi_g = np.linalg.solve(H, g)                             # (Hᵏ)⁻¹gᵏ
        lam = -np.linalg.solve(A @ Hi_At, A @ Hi_g)              # λ^{k+1}
        d = -np.linalg.solve(H, A.T @ lam + g)                   # dᵏ
        t = argmin_t(lambda s: df(x + s * d) @ d, lambda s: mien(x + s * d))   # t_k
        x_moi = x + t * d
        r = np.linalg.norm(df(x_moi) + A.T @ lam)
        if in_bang:
            print(f"{k:>3} {vt(x):>36} {f(x):>14.8f} {vt(lam):>14} {t:>10.6f} {r:>12.2e}")
        x = x_moi
        if r < eps:
            if in_bang:
                print(f"{k + 1:>3} {vt(x):>36} {f(x):>14.8f}")
                print(f"‖∇f(x^(k+1)) + Aᵀλ^(k+1)‖ < ε ⇒ Stop.  x* ≈ {vt(x)},  f* ≈ {f(x):.8f},"
                      f"  λ* ≈ {vt(lam)}")
            return x, lam
    print("Đạt số bước lặp tối đa.")
    return x, lam


# ---------------------------------------------------------------------------
# (b) THUẬT TOÁN 4.2.3 - điểm xuất phát bất kỳ (x⁰ ∈ dom f)
# ---------------------------------------------------------------------------
def newton_xuat_phat_bat_ky(f, df, d2f, mien, A, b, x0, lam0=None, rho=0.25, alpha=0.5,
                            eps=1e-8, max_lap=50, in_bang=True):
    A = np.atleast_2d(np.array(A, dtype=float))
    b = np.atleast_1d(np.array(b, dtype=float))
    x = np.array(x0, dtype=float)
    lam = np.zeros(A.shape[0]) if lam0 is None else np.array(lam0, dtype=float)

    def r(x, lam):                     # r(x, λ) = (∇f(x) + Aᵀλ, Ax − b)
        if not mien(x):
            return math.inf
        return np.linalg.norm(np.r_[df(x) + A.T @ lam, A @ x - b])

    if in_bang:
        print(f"Bước khởi tạo: x⁰ = {vt(x)},  λ⁰ = {vt(lam)},  Ax⁰ − b = {vt(A @ x - b)}"
              f"  (chưa chấp nhận được),  ρ = {rho}, α_m = {alpha}^m")
        print(f"\n{'k':>3} {'xᵏ':>36} {'λᵏ':>14} {'‖r_p‖':>10} {'‖r(xᵏ,λᵏ)‖':>12} {'t_k':>9}")
    for k in range(max_lap):
        # Bước 1
        g, H = df(x), d2f(x)
        rd = g + A.T @ lam                                       # phần dư đối ngẫu
        rp = A @ x - b                                           # phần dư gốc
        nr = r(x, lam)
        if nr <= eps:
            if in_bang:
                print(f"{k:>3} {vt(x):>36} {vt(lam):>14} {np.linalg.norm(rp):>10.2e} {nr:>12.2e}")
                print(f"‖r(xᵏ, λᵏ)‖ ≤ ε ⇒ Stop.  x* ≈ {vt(x)},  f* ≈ {f(x):.8f},  λ* ≈ {vt(lam)}")
            return x, lam
        # Bước 2
        Hi_At = np.linalg.solve(H, A.T)
        delta = -np.linalg.solve(A @ Hi_At, A @ np.linalg.solve(H, rd) - rp)   # (4.2.11)
        d = -np.linalg.solve(H, A.T @ delta + rd)                             # (4.2.10)
        # Bước 3: Thuật toán 4.2.2
        m = 0
        while r(x + alpha ** m * d, lam + alpha ** m * delta) > (1 - rho * alpha ** m) * nr:
            m += 1
        t = alpha ** m
        if in_bang:
            print(f"{k:>3} {vt(x):>36} {vt(lam):>14} {np.linalg.norm(rp):>10.2e} {nr:>12.2e} {t:>9.5f}")
        # Bước 4
        x = x + t * d
        lam = lam + t * delta
    print("Đạt số bước lặp tối đa.")
    return x, lam


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    n = 4
    xs = sp.symbols(f"x1:{n + 1}")
    print("=" * 100)
    print(f"VÍ DỤ 1 (trong slide). Bài toán đường trung tâm với n = {n}:")
    print("   minimize f(x) = −Σ log x_i    subject to  eᵀx = x1 + x2 + ... + xn = 1")
    print(f"   Nghiệm đúng: x* = (1/n, ..., 1/n) = ({1 / n:g}; ...), f* = n·log n = {n * math.log(n):.8f}")
    print("=" * 100)
    f, df, d2f, mien = chuan_bi(-sum(sp.log(v) for v in xs), list(xs), mien=lambda x: np.all(x > 0))
    A, b = [[1] * n], [1]

    print("\n(a) Thuật toán 4.2.1 với điểm xuất phát chấp nhận được x⁰ = (0.1; 0.2; 0.3; 0.4):")
    newton_chap_nhan_duoc(f, df, d2f, mien, A, b, [0.1, 0.2, 0.3, 0.4])

    print("\n(b) Thuật toán 4.2.3 với điểm xuất phát bất kỳ x⁰ = (1; 2; 3; 4) (eᵀx⁰ = 10 ≠ 1):")
    newton_xuat_phat_bat_ky(f, df, d2f, mien, A, b, [1, 2, 3, 4])

    print("\n" + "=" * 100)
    print("VÍ DỤ 2. minimize f(x) = x1² + 2x2² + 3x3² − x1x3   s.t.  x1 + x2 + x3 = 3,  x1 − x2 = 1")
    print("=" * 100)
    x1, x2, x3 = sp.symbols("x1 x2 x3")
    f, df, d2f, mien = chuan_bi(x1 ** 2 + 2 * x2 ** 2 + 3 * x3 ** 2 - x1 * x3, [x1, x2, x3])
    A, b = [[1, 1, 1], [1, -1, 0]], [3, 1]
    print("\n(a) Xuất phát chấp nhận được x⁰ = (2; 1; 0):")
    newton_chap_nhan_duoc(f, df, d2f, mien, A, b, [2, 1, 0])
    print("\n(b) Xuất phát bất kỳ x⁰ = (0; 0; 0):")
    newton_xuat_phat_bat_ky(f, df, d2f, mien, A, b, [0, 0, 0])
    print("Nhận xét: f toàn phương nên cả hai thuật toán cho nghiệm đúng sau 1 bước Newton đầy đủ.")


# ---------------------------------------------------------------------------
# NHẬP DỮ LIỆU TỪ BÀN PHÍM (có hướng dẫn từng bước)
# ---------------------------------------------------------------------------
HUONG_DAN = """\
BÀI TOÁN:  minimize f(x)  subject to  Ax = b     (f lồi, khả vi cấp 2;  rank A = số hàng)
Chương trình sẽ hỏi lần lượt 5 bước; trước mỗi bước có khung giải thích cách xác định."""


def nhap_va_giai():
    import nhap_lieu as nl
    T = 5
    f_mau = "-log(x1) - log(x2) - log(x3) - log(x4)"
    nl.buoc(1, T, "SỐ BIẾN n", *nl.GT_N_BIEN[:3],
            "Ví dụ đường trung tâm: f = −Σ log x_i với n = 4  ⇒  n = 4.")
    n = nl.doc_so_nguyen("Số biến n", 4)
    bien = nl.tao_bien(n)
    nl.buoc(2, T, "HÀM MỤC TIÊU f(x) (lồi, khả vi cấp 2)", *nl.GT_HAM,
            "Ví dụ: f = −Σ_{i=1}^{4} log x_i  ⇒ gõ: " + f_mau,
            "(Chú ý: Σ phải viết khai triển từng số hạng.)")
    f_bt = nl.doc_bieu_thuc("Hàm f(x) =", bien, f_mau if n == 4 else None, ten="f(x)")
    mau = nl.la_mau(f_bt, f_mau, bien)
    nl.buoc(3, T, "CÁC RÀNG BUỘC ĐẲNG THỨC Ax = b",
            "Mỗi dòng là một hàng của hệ Ax = b, dùng dấu  = ;  Enter trống để kết thúc.",
            "Ví dụ: eᵀx = x1 + x2 + x3 + x4 = 1  ⇒ gõ:  x1 + x2 + x3 + x4 = 1   (hoặc  1 1 1 1 = 1)",
            "Yêu cầu: các hàng độc lập tuyến tính (rank A = số ràng buộc).")
    rb = nl.doc_he_rang_buoc_tuyen_tinh(n, None, ["x1 + x2 + x3 + x4 = 1"] if mau else [],
                                        cac_dau=("=",), kieu="float")
    if not rb:
        print("⚠ Cần ít nhất một ràng buộc đẳng thức (nếu không có ràng buộc, dùng Bài 11).")
        return
    A = np.array([a for a, _, _ in rb], dtype=float)
    b = np.array([bi for _, _, bi in rb], dtype=float)
    if np.linalg.matrix_rank(A) < len(rb):
        print("⚠ rank(A) < số ràng buộc (có ràng buộc phụ thuộc tuyến tính). Hãy bỏ bớt ràng buộc thừa.")
        return
    print(f"\nBài toán:  minimize f(x) = {nl.dang_toan(f_bt)}")
    for a, _, bi in rb:
        print(f"           {nl.bieu_thuc_tuyen_tinh(a)} = {nl.ps(bi)}")
    nl.buoc(4, T, "CHỌN THUẬT TOÁN",
            "(a) Thuật toán 4.2.1: điểm xuất phát x⁰ CHẤP NHẬN ĐƯỢC (Ax⁰ = b).",
            "(b) Thuật toán 4.2.3: điểm xuất phát x⁰ BẤT KỲ (chỉ cần thuộc miền xác định của f).",
            "Đề yêu cầu cả hai trường hợp ⇒ chọn 3.")
    ch = nl.chon("Thuật toán", ["(a) Thuật toán 4.2.1 - x⁰ chấp nhận được",
                                "(b) Thuật toán 4.2.3 - x⁰ bất kỳ",
                                "Chạy cả hai"], "3")
    F_an_toan = nl.ham_so(f_bt, bien)
    f, df, d2f, mien = chuan_bi(f_bt, bien, mien=lambda x: np.isfinite(F_an_toan(x)))
    nl.buoc(5, T, "ĐIỂM XUẤT PHÁT x⁰",
            "(a) cần Ax⁰ = b: thay x⁰ vào từng ràng buộc để kiểm tra. Ví dụ x⁰ = (0.1; 0.2; 0.3; 0.4)",
            "    vì 0.1 + 0.2 + 0.3 + 0.4 = 1. (Nếu nhập sai, chương trình gợi ý nghiệm A⁺b.)",
            "(b) x⁰ bất kỳ thuộc miền xác định của f: hàm có log(x_i) thì cần mọi x_i > 0,",
            "    ví dụ x⁰ = (1; 2; 3; 4) (không cần thỏa Ax⁰ = b).")
    if ch in (1, 3):
        x0 = np.array(nl.doc_vector(f"(a) x⁰ chấp nhận được, Ax⁰ = b ({n} số)", n, "0.1 0.2 0.3 0.4" if mau else None))
        if np.linalg.norm(A @ x0 - b) > 1e-9:
            xs = np.linalg.pinv(A) @ b
            print(f"   ⚠ Ax⁰ ≠ b. Gợi ý một nghiệm của Ax = b: x = A⁺b = {vt(xs)}")
        elif not mien(x0):
            print("   ⚠ x⁰ không thuộc miền xác định của f.")
        else:
            newton_chap_nhan_duoc(f, df, d2f, mien, A, b, x0)
    if ch in (2, 3):
        x0 = np.array(nl.doc_vector(f"(b) x⁰ bất kỳ thuộc dom f ({n} số)", n, "1 2 3 4" if mau else None))
        if not mien(x0):
            print("   ⚠ x⁰ không thuộc miền xác định của f.")
        else:
            newton_xuat_phat_bat_ky(f, df, d2f, mien, A, b, x0)


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 16. NEWTON GIẢI QUY HOẠCH LỒI VỚI RÀNG BUỘC TUYẾN TÍNH Ax = b", vi_du_mau, nhap_va_giai, HUONG_DAN)
