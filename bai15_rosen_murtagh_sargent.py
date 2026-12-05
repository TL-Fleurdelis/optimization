"""
BÀI 15. GIẢI THUẬT ROSEN, MURTAGH VÀ SARGENT GIẢI QUY HOẠCH LỒI DẠNG TỔNG QUÁT
(Theo slide "Quy hoạch lồi 2", mục 4.2.3 - 4.2.4)
(Đề bài chỉ yêu cầu trình bày; chương trình này làm thêm theo mục "Thực hành")

Xét bài toán QHL dạng tổng quát:
        Tìm Min{ F(x) | x ∈ C },  C = {x ∈ ℝⁿ | g_i(x) ≤ 0, i = 1..m},   (4.6)
F(x), g_i(x) là các hàm lồi, với các giả thiết bổ sung:
  A1. F(x), g_i(x) là các hàm khả vi liên tục;
  A2. ∃x⁰ ∈ C sao cho g_i(x⁰) < 0 với mọi ràng buộc phi tuyến (Slater);
  A3. Tập C giới nội; khi ấy tồn tại đa diện Q ⊃ C.

Với mỗi a ∈ C đặt  P(a) = {x ∈ ℝⁿ | ⟨∇g_i(a), x − a⟩ + g_i(a) ≤ 0, i = 1..m}   (4.8)
Khi đó C ⊂ P(a) (tuyến tính hóa các ràng buộc tại a).

Thuật toán Rosen, Murtagh và Sargent
Bước khởi tạo. Tìm phương án xuất phát x¹ ∈ C.
Bước lặp thứ k = 1, 2, 3, ...  Giải quy hoạch tuyến tính:
        x̄ᵏ = argmin{ ⟨∇F(xᵏ), x − xᵏ⟩ | x ∈ P(xᵏ) ∩ Q }.
  Đặt η_k = ⟨∇F(xᵏ), x̄ᵏ − xᵏ⟩.
  a) Nếu η_k ≥ 0 thì F(x) − F(xᵏ) ≥ ⟨∇F(xᵏ), x − xᵏ⟩ ≥ 0 ∀x ∈ P(xᵏ) ∩ Q,
     do đó xᵏ là phương án tối ưu.
  b) Nếu η_k < 0 thì lấy hướng chấp nhận được
        zᵏ = (x̄ᵏ − xᵏ) + γ_k(x⁰ − xᵏ),
     với η⁰_k = ⟨∇F(xᵏ), x⁰ − xᵏ⟩ và γ_k = min{1, −η_k/(2η⁰_k)} nếu η⁰_k > 0
     (γ_k = 1 nếu η⁰_k ≤ 0), để ⟨∇F(xᵏ), zᵏ⟩ < 0.
     Chọn x^{k+1} = xᵏ + α_k zᵏ sao cho
        F(x^{k+1}) = min{ F(xᵏ + αzᵏ) | α ≥ 0, xᵏ + αzᵏ ∈ C }
     rồi chuyển sang bước lặp tiếp theo.
Định lý 4.4: dãy {F(xᵏ)} giảm dần đến F* = min_{x∈C} F(x) và
             0 ≤ F(xᵏ) − F* ≤ −⟨∇F(xᵏ), x̄ᵏ − xᵏ⟩.
"""

import math
import numpy as np
import sympy as sp
from nhap_lieu import dang_toan

EPS = 1e-9
F1 = (3 - math.sqrt(5)) / 2
F2 = (math.sqrt(5) - 1) / 2


def vt(x, nd=6):
    return "(" + "; ".join(f"{round(float(v), nd) + 0.0:g}" for v in x) + ")"


# ---------------------------------------------------------------------------
# Thuật toán đơn hình (hai pha) để giải các QHTT phụ:  min cᵀx, Ax = b, x ≥ 0
# ---------------------------------------------------------------------------
def in_bang_dh(c, J, Z, xJ, delta, f, ten):
    n = len(c)
    w = 9
    print(f"      {ten}")
    print(f"      {'cJ':>{w}}{'J':>{w}}{'xJ':>{w}}" + "".join(f"{v:>{w}.4g}" for v in c))
    for i, j in enumerate(J):
        print(f"      {c[j]:>{w}.4g}{'x' + str(j + 1):>{w}}{xJ[i]:>{w}.4g}"
              + "".join(f"{Z[i][k]:>{w}.4g}" for k in range(n)))
    print(f"      {'Δk':>{2 * w}}{f:>{w}.4g}" + "".join(f"{d + 0.0:>{w}.4g}" for d in delta))


def lap_don_hinh(c, J, Z, xJ, in_bang=False, ten="", max_lap=100):
    m, n = Z.shape
    for k in range(max_lap):
        cB = c[J]
        delta = cB @ Z - c                       # Δ_s = Σ c_j z_js − c_s
        if in_bang:
            in_bang_dh(c, J, Z, xJ, delta, cB @ xJ, f"{ten} - bảng {k + 1}")
        if np.all(delta <= EPS):
            return "toi_uu"
        s = int(np.argmax(delta))
        if np.all(Z[:, s] <= EPS):
            return "khong_bi_chan"
        theta = np.array([xJ[i] / Z[i, s] if Z[i, s] > EPS else np.inf for i in range(m)])
        r = int(np.argmin(theta))
        pt = Z[r, s]
        Z[r] /= pt
        xJ[r] /= pt
        for i in range(m):
            if i != r and abs(Z[i, s]) > EPS:
                xJ[i] -= Z[i, s] * xJ[r]
                Z[i] -= Z[i, s] * Z[r]
        J[r] = s
    return "qua_so_lap"


def don_hinh_hai_pha(c, A, b, in_bang=False):
    """Trả về (x, trạng thái) của QHTT min cᵀx, Ax = b, x ≥ 0."""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)
    m, n = A.shape
    am = b < 0
    A[am] *= -1
    b[am] *= -1
    # Pha 1: thêm biến giả cho mọi hàng
    Z = np.hstack([A, np.eye(m)])
    J = np.arange(n, n + m)
    xJ = b.copy()
    cP = np.r_[np.zeros(n), np.ones(m)]
    lap_don_hinh(cP, J, Z, xJ, False, "Pha 1")   # chỉ in bảng của Pha 2
    if cP[J] @ xJ > 1e-7:
        return None, "vo_nghiem"
    # đưa biến giả còn lại ra khỏi cơ sở
    giu = []
    for i in range(m):
        if J[i] >= n:
            s = next((j for j in range(n) if j not in J and abs(Z[i, j]) > EPS), None)
            if s is None:
                continue              # ràng buộc thừa
            pt = Z[i, s]
            Z[i] /= pt
            xJ[i] /= pt
            for t in range(m):
                if t != i and abs(Z[t, s]) > EPS:
                    xJ[t] -= Z[t, s] * xJ[i]
                    Z[t] -= Z[t, s] * Z[i]
            J[i] = s
        giu.append(i)
    J, Z, xJ = J[giu], Z[giu][:, :n], xJ[giu]
    # Pha 2
    tt = lap_don_hinh(c, J, Z, xJ, in_bang, "QHTT phụ")
    if tt != "toi_uu":
        return None, tt
    x = np.zeros(n)
    x[J] = xJ
    return x, "toi_uu"


def dua_ve_chinh_tac(A_ub, b_ub):
    """Ax ≤ b, x ≥ 0  →  [A | I] (x, s) = b, (x, s) ≥ 0 (thêm biến bù)."""
    A_ub = np.array(A_ub, dtype=float)
    m = A_ub.shape[0]
    return np.hstack([A_ub, np.eye(m)]), np.array(b_ub, dtype=float)


# ---------------------------------------------------------------------------
# Tìm λ ∈ [0, 1] bằng lát cắt vàng
# ---------------------------------------------------------------------------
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
    lam = (a + b) / 2
    # so sánh thêm với hai đầu mút (nghiệm có thể đạt tại λ = 0 hoặc λ = 1)
    return min([lam, 0.0, 1.0] if a < 1e-9 or b > 1 - 1e-9 else [lam], key=phi)


# ---------------------------------------------------------------------------
# THUẬT TOÁN ROSEN - MURTAGH - SARGENT
# ---------------------------------------------------------------------------
def rosen_murtagh_sargent(F_expr, bien, g_phi_tuyen, A_q, b_q, x0, eps=1e-6, max_lap=100):
    """
    F_expr       : hàm mục tiêu (sympy)
    g_phi_tuyen  : danh sách các ràng buộc phi tuyến g_i(x) ≤ 0 (sympy)
    A_q, b_q     : đa diện Q = {x : A_q x ≤ b_q, x ≥ 0} ⊃ C (chứa luôn các
                   ràng buộc tuyến tính của C)
    x0           : điểm thỏa mãn Slater, cũng là phương án xuất phát x¹ = x⁰
    """
    n = len(bien)
    A_q = np.array(A_q, dtype=float)
    b_q = np.array(b_q, dtype=float)
    grad = [sp.diff(F_expr, v) for v in bien]
    print("F(x) =", dang_toan(F_expr), ";   ∇F(x) = (" + ";  ".join(dang_toan(g) for g in grad) + ")")
    F = (lambda f: (lambda x: float(f(x))))(sp.lambdify([bien], F_expr, "numpy"))
    dFf = sp.lambdify([bien], grad, "numpy")
    dF = lambda x: np.array(dFf(x), dtype=float)
    gs, dgs = [], []
    for i, g in enumerate(g_phi_tuyen, 1):
        dg = [sp.diff(g, v) for v in bien]
        print(f"Ràng buộc phi tuyến thứ {i}: g(x) = {dang_toan(g)} ≤ 0 ;   ∇g(x) = (" + ";  ".join(dang_toan(t) for t in dg) + ")")
        gs.append((lambda f: (lambda x: float(f(x))))(sp.lambdify([bien], g, "numpy")))
        dgs.append((lambda f: (lambda x: np.array(f(x), dtype=float)))(sp.lambdify([bien], dg, "numpy")))

    def thuoc_C(x):
        return (np.all(x >= -1e-12) and np.all(A_q @ x <= b_q + 1e-12)
                and all(g(x) <= 1e-12 for g in gs))

    x0 = np.array(x0, dtype=float)
    print(f"Bước khởi tạo: x⁰ = {vt(x0)}, g(x⁰) = {vt([g(x0) for g in gs])} < 0  ⇒ chọn x¹ = x⁰.")
    x = x0.copy()
    for k in range(1, max_lap + 1):
        gF = dF(x)
        # Xây dựng P(xᵏ):  ⟨∇g_i(xᵏ), x⟩ ≤ ⟨∇g_i(xᵏ), xᵏ⟩ − g_i(xᵏ)
        A_P = np.array([dg(x) for dg in dgs])
        b_P = np.array([dg(x) @ x - g(x) for g, dg in zip(gs, dgs)])
        A_ub = np.vstack([A_P, A_q])
        b_ub = np.r_[b_P, b_q]
        A_ct, b_ct = dua_ve_chinh_tac(A_ub, b_ub)
        x_ngang, tt = don_hinh_hai_pha(np.r_[gF, np.zeros(len(b_ub))], A_ct, b_ct)
        x_ngang = x_ngang[:n]
        eta = gF @ (x_ngang - x)
        print(f"\nBước lặp k = {k}:  xᵏ = {vt(x)},  F(xᵏ) = {F(x):.6f},  ∇F(xᵏ) = {vt(gF)}")
        for i in range(len(gs)):
            print(f"   P(xᵏ): {A_P[i, 0]:+.4f}·x1 " + " ".join(f"{A_P[i, j]:+.4f}·x{j + 1}" for j in range(1, n))
                  + f" ≤ {b_P[i]:.4f}")
        print(f"   QHTT trên P(xᵏ) ∩ Q  ⇒  x̄ᵏ = {vt(x_ngang)},  η_k = {eta:.6f}")
        if eta >= -eps:
            print(f"   a) η_k ≥ 0 ⇒ xᵏ là phương án tối ưu.")
            print(f"\nKết luận: x* ≈ {vt(x)},  F* ≈ {F(x):.6f}")
            return x
        eta0 = gF @ (x0 - x)
        gamma = min(1.0, -eta / (2 * eta0)) if eta0 > 0 else 1.0
        if np.allclose(x, x0):
            gamma = 0.0                  # x⁰ − xᵏ = 0 nên số hạng này không ảnh hưởng
        z = (x_ngang - x) + gamma * (x0 - x)
        # α_max = max{α ≥ 0 : xᵏ + αzᵏ ∈ C}  (tìm bằng chia đôi)
        a_tren = 1.0
        while thuoc_C(x + a_tren * z) and a_tren < 1e6:
            a_tren *= 2
        a_duoi = 0.0
        for _ in range(60):
            giua = (a_duoi + a_tren) / 2
            if thuoc_C(x + giua * z):
                a_duoi = giua
            else:
                a_tren = giua
        alpha_max = a_duoi
        alpha = lat_cat_vang(lambda t: F(x + t * z), 0.0, alpha_max) if alpha_max > 0 else 0.0
        alpha = min([alpha, alpha_max], key=lambda t: F(x + t * z))
        print(f"   b) η⁰_k = {eta0:.6f}, γ_k = {gamma:.6f},  zᵏ = {vt(z)}")
        print(f"      α_max = max{{α : xᵏ + αzᵏ ∈ C}} = {alpha_max:.6f},  α_k = argmin F(xᵏ + αzᵏ) = {alpha:.6f}")
        x = x + alpha * z
        print(f"      x^(k+1) = {vt(x)}")
    print("Đạt số bước lặp tối đa.")
    return x


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    x1, x2 = sp.symbols("x1 x2")

    print("=" * 90)
    print("VÍ DỤ 4.3 (trong slide). Giải bài toán quy hoạch lồi:")
    print("   F(x) = 8x1² + 10x2² + 12x1x2 + 50x1 − 80x2 → min")
    print("   g1(x) = x1 + x2 − 1 ≤ 0,   g2(x) = 8x1² + x2² − 2 ≤ 0,   x1, x2 ≥ 0")
    print("   Đa diện Q = {x : x1 + x2 − 1 ≤ 0;  x1 − 1/2 ≤ 0;  x1, x2 ≥ 0} ⊃ C")
    print("=" * 90)
    rosen_murtagh_sargent(8 * x1 ** 2 + 10 * x2 ** 2 + 12 * x1 * x2 + 50 * x1 - 80 * x2, [x1, x2],
                          [8 * x1 ** 2 + x2 ** 2 - 2], A_q=[[1, 1], [1, 0]], b_q=[1, 0.5], x0=[0, 0])


# ---------------------------------------------------------------------------
# NHẬP DỮ LIỆU TỪ BÀN PHÍM (có hướng dẫn từng bước)
# ---------------------------------------------------------------------------
HUONG_DAN = """\
BÀI TOÁN:  F(x) → min,  C = {x : g_i(x) ≤ 0, x ≥ 0}   (F, g_i lồi);  cần đa diện Q ⊃ C
Chương trình sẽ hỏi lần lượt 5 bước; trước mỗi bước có khung giải thích cách xác định."""


def nhap_va_giai():
    import nhap_lieu as nl
    T = 5
    F_mau = "8x1^2 + 10x2^2 + 12x1x2 + 50x1 - 80x2"
    nl.buoc(1, T, "SỐ BIẾN n", *nl.GT_N_BIEN[:3], "Ví dụ 4.3: n = 2.")
    n = nl.doc_so_nguyen("Số biến n", 2)
    bien = nl.tao_bien(n)
    nl.buoc(2, T, "HÀM MỤC TIÊU F(x) (hàm lồi)", *nl.GT_HAM, "Ví dụ 4.3: " + F_mau)
    F_bt = nl.doc_bieu_thuc("Hàm F(x) =", bien, F_mau if n == 2 else None)
    mau = nl.la_mau(F_bt, F_mau, bien)
    nl.buoc(3, T, "CÁC RÀNG BUỘC PHI TUYẾN g_i(x) ≤ 0",
            "Chỉ nhập các ràng buộc PHI TUYẾN (có x², x1x2, log, ...); ràng buộc tuyến tính để ở bước 4.",
            "Mỗi dòng một ràng buộc, Enter trống để kết thúc. Có thể viết  vế trái <= vế phải.",
            "Ví dụ 4.3:  g2(x) = 8x₁² + x₂² − 2 ≤ 0   ⇒ gõ:  8x1^2 + x2^2 <= 2")
    g = nl.doc_rang_buoc_phi_tuyen(bien, ["8x1^2 + x2^2 <= 2"] if mau else [])
    nl.buoc(4, T, "ĐA DIỆN Q ⊃ C (các ràng buộc TUYẾN TÍNH, dạng ≤)",
            "Q gồm: (1) các ràng buộc tuyến tính của C;  (2) thêm cận để Q bị chặn và chứa C.",
            "Cách tìm cận: từ ràng buộc phi tuyến suy ra, ví dụ 8x₁² + x₂² ≤ 2 ⇒ x₁ ≤ 1/2 (và x₂ ≤ √2).",
            "Ví dụ 4.3:  Q = {x1 + x2 − 1 ≤ 0;  x1 − 1/2 ≤ 0;  x ≥ 0}  ⇒ gõ 2 dòng:",
            "            x1 + x2 <= 1        và        x1 <= 1/2",
            "Không nhập x ≥ 0 (đã mặc định). Enter trống để kết thúc.")
    rb = nl.doc_he_rang_buoc_tuyen_tinh(n, None, ["x1 + x2 <= 1", "x1 <= 1/2"] if mau else [],
                                        cac_dau=("<=",), kieu="float", ten="Ràng buộc của Q")
    nl.buoc(5, T, "ĐIỂM XUẤT PHÁT x⁰ (điểm Slater)",
            "x⁰ phải thuộc C và thỏa CHẶT mọi ràng buộc phi tuyến: g_i(x⁰) < 0 (điều kiện Slater).",
            "Cách xác định: thử điểm đơn giản như 0 0: ví dụ 4.3 có g2(0, 0) = −2 < 0 ⇒ x⁰ = (0; 0).")
    x0 = np.array(nl.doc_vector(f"Điểm xuất phát x⁰ ({n} số)", n, "0 0" if mau else None))
    A_q = np.array([a for a, _, _ in rb], dtype=float).reshape(len(rb), n)
    b_q = np.array([bi for _, _, bi in rb], dtype=float)
    gv = [float(gi.subs(dict(zip(bien, x0)))) for gi in g]
    if any(v >= 0 for v in gv) or np.any(x0 < 0) or np.any(A_q @ x0 > b_q + 1e-12):
        print("⚠ x⁰ không thỏa mãn: g_i(x⁰) < 0, x⁰ ≥ 0 và x⁰ ∈ Q. Hãy chọn điểm khác.")
        return
    rosen_murtagh_sargent(F_bt, bien, g, A_q, b_q, x0)


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 15. GIẢI THUẬT ROSEN - MURTAGH - SARGENT", vi_du_mau, nhap_va_giai, HUONG_DAN)
