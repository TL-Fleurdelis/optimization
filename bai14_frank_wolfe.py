"""
BÀI 14. GIẢI THUẬT FRANK - WOLFE GIẢI QUY HOẠCH LỒI RÀNG BUỘC TUYẾN TÍNH
(Theo slide "Quy hoạch lồi 2", mục 4.2.2)

Bài toán quy hoạch lồi với ràng buộc tuyến tính:
        Min { F(x) : x ∈ C = {x ∈ ℝⁿ : Ax ≤ b, x ≥ 0} }
F(x) là hàm lồi, A = (a_ij)_{m×n}, b ∈ ℝᵐ; C là tập lồi đa diện.
(Chương trình đưa Ax ≤ b về dạng chính tắc bằng các biến bù; cũng có thể
 cho trực tiếp C ở dạng chính tắc Ax = b, x ≥ 0.)

Ý tưởng: tại bước k tuyến tính hóa hàm mục tiêu và dùng QHTT để tìm
phương án, sao cho dãy {F(xᵏ)} giảm dần đến F* = min_{x∈C} F(x).
Giả thiết: I. F khả vi liên tục;
           II. ∀xᵏ ∈ C hàm tuyến tính ⟨∇F(xᵏ), x⟩ bị chặn dưới trên C.

Thuật toán Frank-Wolfe
Khởi tạo. Chọn phương án bất kỳ x¹ ∈ C (có thể dùng đơn hình hai pha).
Bước lặp thứ k = 1, 2, 3, ...  Khi đã có xᵏ, giải QHTT phụ:
        x̄ᵏ = argmin{ ⟨∇F(xᵏ), x − xᵏ⟩ | x ∈ C }.
  a. Nếu ⟨∇F(xᵏ), x̄ᵏ − xᵏ⟩ ≥ 0 thì dừng, xᵏ là lời giải tối ưu.
  b. Nếu ⟨∇F(xᵏ), x̄ᵏ − xᵏ⟩ < 0 thì giải bài toán
        λ_k = argmin{ F(xᵏ + λ(x̄ᵏ − xᵏ)) | 0 ≤ λ ≤ 1 },
     đặt x^{k+1} = xᵏ + λ_k(x̄ᵏ − xᵏ) và quay lại bước lặp thứ k+1.
Định lý 4.3:  0 ≤ F(xᵏ) − F* ≤ −⟨∇F(xᵏ), x̄ᵏ − xᵏ⟩ (cận sai số).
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
# THUẬT TOÁN FRANK - WOLFE
# ---------------------------------------------------------------------------
def frank_wolfe(F_expr, bien, A, b, x1=None, eps=1e-6, max_lap=100, in_bang_qhtt=False):
    """A, b: ràng buộc dạng chính tắc Ax = b, x ≥ 0 (biến x gồm cả biến bù).
    F_expr chỉ phụ thuộc các biến đầu tiên 'bien'."""
    n_goc = len(bien)
    grad = [sp.diff(F_expr, v) for v in bien]
    print("F(x) =", dang_toan(F_expr))
    print("∇F(x) = (" + ";  ".join(dang_toan(g) for g in grad) + ")")
    Ff = sp.lambdify([bien], F_expr, "numpy")
    dFf = sp.lambdify([bien], grad, "numpy")
    A = np.array(A, dtype=float)
    N = A.shape[1]
    F = lambda x: float(Ff(x[:n_goc]))
    dF = lambda x: np.r_[np.array(dFf(x[:n_goc]), dtype=float), np.zeros(N - n_goc)]

    # ---- Khởi tạo ----
    if x1 is None:
        x, tt = don_hinh_hai_pha(np.zeros(N), A, b)
        if x is None:
            print("Tập ràng buộc C rỗng.")
            return None
        print(f"Khởi tạo: dùng đơn hình hai pha tìm được x¹ = {vt(x)}")
    else:
        x = np.array(x1, dtype=float)
        print(f"Khởi tạo: chọn x¹ = {vt(x)}")
    for k in range(1, max_lap + 1):
        g = dF(x)
        print(f"\nBước lặp thứ k = {k}:  xᵏ = {vt(x)},  F(xᵏ) = {F(x):.6f}")
        print(f"   ∇F(xᵏ) = {vt(g)}")
        # QHTT phụ: x̄ᵏ = argmin ⟨∇F(xᵏ), x⟩, x ∈ C
        x_ngang, tt = don_hinh_hai_pha(g, A, b, in_bang=in_bang_qhtt)
        if x_ngang is None:
            print("   QHTT phụ không bị chặn dưới (vi phạm giả thiết II).")
            return None
        eta = g @ (x_ngang - x)
        print(f"   Giải QHTT  min ⟨∇F(xᵏ), x⟩, x ∈ C  ⇒  x̄ᵏ = {vt(x_ngang)}")
        print(f"   ⟨∇F(xᵏ), x̄ᵏ − xᵏ⟩ = {eta:.6f}   (cận sai số: F(xᵏ) − F* ≤ {max(-eta, 0) + 0.0:.6f})")
        if eta >= -eps * (1 + abs(F(x))):        # (dùng sai số tương đối ε để tránh sai số làm tròn)
            print(f"   ⇒ a. ⟨∇F(xᵏ), x̄ᵏ − xᵏ⟩ ≥ 0: Stop, xᵏ là lời giải tối ưu.")
            print(f"\nKết luận: x* = {vt(x[:n_goc])},  F* = {F(x):.6f}")
            return x
        d = x_ngang - x
        lam = lat_cat_vang(lambda t: F(x + t * d), 0.0, 1.0)
        x = x + lam * d
        print(f"   ⇒ b. λ_k = argmin{{F(xᵏ + λ(x̄ᵏ − xᵏ)) | 0 ≤ λ ≤ 1}} = {lam:.6f}")
        print(f"        x^(k+1) = xᵏ + λ_k(x̄ᵏ − xᵏ) = {vt(x)}")
    print("Đạt số bước lặp tối đa.")
    return x


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    x1, x2, x3 = sp.symbols("x1 x2 x3")

    print("=" * 90)
    print("VÍ DỤ 4.1 (trong slide). Giải bài toán quy hoạch lồi:")
    print("   F(x) = 8x1² + 10x2² + 12x1x2 + 50x1 − 80x2 → min")
    print("   g1(x) = x1 + x2 − 1 ≤ 0,   g2(x) = x1 − 1/2 ≤ 0,   x1, x2 ≥ 0")
    print("=" * 90)
    A, b = dua_ve_chinh_tac([[1, 1], [1, 0]], [1, 0.5])
    print("Thêm biến bù x3, x4: x1 + x2 + x3 = 1,  x1 + x4 = 1/2")
    frank_wolfe(8 * x1 ** 2 + 10 * x2 ** 2 + 12 * x1 * x2 + 50 * x1 - 80 * x2, [x1, x2],
                A, b, x1=[0, 0, 1, 0.5])

    print("\n" + "=" * 90)
    print("VÍ DỤ 4.2 (trong slide). Giải bài toán quy hoạch lồi:")
    print("   f(x) = x1² + 2x2² + 3x3² − x1x2 − 2x1x3 − x2x3 + 10x1 + 9x2 − 26x3 → min")
    print("   x1 +  x2 +  x3 + x4           = 4")
    print("   x1 + 2x2 +  x3      − x5      = 3")
    print("  2x1 + 2x2 +  x3      − x5 + x6 = 4")
    print("   xj ≥ 0, j = 1..6")
    print("=" * 90)
    f42 = (x1 ** 2 + 2 * x2 ** 2 + 3 * x3 ** 2 - x1 * x2 - 2 * x1 * x3 - x2 * x3
           + 10 * x1 + 9 * x2 - 26 * x3)
    A = [[1, 1, 1, 1, 0, 0], [1, 2, 1, 0, -1, 0], [2, 2, 1, 0, -1, 1]]
    b = [4, 3, 4]
    frank_wolfe(f42, [x1, x2, x3], A, b, in_bang_qhtt=True)


# ---------------------------------------------------------------------------
# NHẬP DỮ LIỆU TỪ BÀN PHÍM (có hướng dẫn từng bước)
# ---------------------------------------------------------------------------
HUONG_DAN = """\
BÀI TOÁN:  F(x) → min,  x ∈ C = {x ∈ ℝⁿ : các ràng buộc TUYẾN TÍNH,  x ≥ 0}   (F lồi, khả vi)
Chương trình sẽ hỏi lần lượt 4 bước; trước mỗi bước có khung giải thích cách xác định."""


def nhap_va_giai():
    import nhap_lieu as nl
    T = 4
    F_mau = "8x1^2 + 10x2^2 + 12x1x2 + 50x1 - 80x2"
    nl.buoc(1, T, "SỐ BIẾN n", *nl.GT_N_BIEN[:3],
            "Ví dụ 4.1: F(x1, x2), ràng buộc theo x1, x2  ⇒  n = 2.")
    n = nl.doc_so_nguyen("Số biến n", 2)
    bien = nl.tao_bien(n)
    nl.buoc(2, T, "HÀM MỤC TIÊU F(x) (hàm lồi)", *nl.GT_HAM,
            "Ví dụ 4.1: F = 8x₁² + 10x₂² + 12x₁x₂ + 50x₁ − 80x₂  ⇒ gõ: " + F_mau)
    F_bt = nl.doc_bieu_thuc("Hàm F(x) =", bien, F_mau if n == 2 else None)
    mau = nl.la_mau(F_bt, F_mau, bien)
    nl.buoc(3, T, "CÁC RÀNG BUỘC TUYẾN TÍNH CỦA TẬP C",
            "Mỗi dòng một ràng buộc dạng  vế trái  (<= | >= | =)  vế phải;  Enter trống để kết thúc.",
            "Nếu đề viết dạng g(x) ≤ 0 thì chuyển hằng số sang vế phải hoặc nhập nguyên dạng đó:",
            "   g1(x) = x1 + x2 − 1 ≤ 0   ⇒ gõ:  x1 + x2 <= 1     (hoặc  x1 + x2 - 1 <= 0)",
            "   g2(x) = x1 − 1/2 ≤ 0      ⇒ gõ:  x1 <= 1/2",
            "KHÔNG nhập x1 ≥ 0, x2 ≥ 0 (đã mặc định). Chương trình tự thêm biến bù về dạng Ax = b.")
    rb = nl.doc_he_rang_buoc_tuyen_tinh(n, None, ["x1 + x2 <= 1", "x1 <= 1/2"] if mau else [], kieu="float")
    if not rb:
        print("⚠ Cần ít nhất một ràng buộc để tập C bị chặn.")
        return
    ky = {"<=": "≤", ">=": "≥", "=": "="}
    print(f"\nBài toán:  F(x) = {nl.dang_toan(F_bt)} → min")
    for a, d, bi in rb:
        print(f"      {nl.bieu_thuc_tuyen_tinh(a):>30}  {ky[d]}  {nl.ps(bi)}")
    print(f"      x_j ≥ 0, j = 1..{n}")
    so_bu = sum(d != "=" for _, d, _ in rb)
    A = np.zeros((len(rb), n + so_bu))
    b = np.array([bi for _, _, bi in rb], dtype=float)
    k = n
    for i, (a, d, _) in enumerate(rb):
        A[i, :n] = a
        if d != "=":
            A[i, k] = 1.0 if d == "<=" else -1.0
            k += 1
    if so_bu:
        print(f"Thêm {so_bu} biến bù x{n + 1}..x{n + so_bu} ≥ 0 để đưa về dạng chính tắc Ax = b.")
    nl.buoc(4, T, "PHƯƠNG ÁN XUẤT PHÁT x¹ ∈ C",
            "x¹ phải thỏa mãn MỌI ràng buộc ở bước 3 và x¹ ≥ 0. Nhập n số.",
            "Cách xác định: lấy theo đề (Ví dụ 4.1 chọn x¹ = (0; 0)); hoặc thử điểm 0 0 ...",
            "nếu thỏa ràng buộc. Nhấn Enter trống để chương trình tự tìm bằng đơn hình hai pha.")
    s = nl.hoi(f"Phương án xuất phát x¹ ({n} số; Enter = đơn hình hai pha)", "0 0" if mau else "")
    x1 = None
    if s:
        x = np.array([float(nl._so(t, "float")) for t in s.replace(",", " ").split()])
        if len(x) != n:
            print(f"   ⚠ Cần {n} số ⇒ dùng đơn hình hai pha.")
        else:
            bu, dung_dang_thuc = [], True
            for a, d, bi in rb:
                if d == "<=":
                    bu.append(bi - np.dot(a, x))     # biến bù = b_i − a_i·x
                elif d == ">=":
                    bu.append(np.dot(a, x) - bi)
                elif abs(np.dot(a, x) - bi) > 1e-9:
                    dung_dang_thuc = False
            if dung_dang_thuc and np.all(x >= -1e-12) and all(v >= -1e-9 for v in bu):
                x1 = np.r_[x, bu]                    # x¹ kèm giá trị các biến bù
            else:
                print("   ⚠ x¹ không thuộc C ⇒ dùng đơn hình hai pha.")
    frank_wolfe(F_bt, bien, A, b, x1=x1)


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 14. GIẢI THUẬT FRANK - WOLFE", vi_du_mau, nhap_va_giai, HUONG_DAN)
