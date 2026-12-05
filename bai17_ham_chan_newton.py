"""
BÀI 17. THUẬT TOÁN HÀM CHẮN NEWTON GIẢI QUY HOẠCH LỒI TỔNG QUÁT
(Theo slide "Quy hoạch lồi 2 - PP Newton", mục 4.2.4)

Bài toán tối ưu lồi:
        minimize f(x)
        subject to  Ax = b,  g_i(x) ≤ 0,  i = 1, 2, ..., m          (4.2.3)
f, g_i lồi, khả vi liên tục đến cấp hai, rank(A) = số hàng của A.

Tương đương:  minimize f(x) + Σ I₋(g_i(x))  s.t. Ax = b,
với hàm chỉ I₋(t) = 0 nếu t ≤ 0, = +∞ nếu t > 0. Xấp xỉ I₋(t) bởi
h_τ(t) = −(1/τ)·log(−t) (τ > 0 là tham số điều khiển, h_τ → I₋ khi τ → ∞)
ta được bài toán P(τ):
        minimize F_τ(x) = τf(x) − Σ log(−g_i(x)) = τf(x) + g(x)
        subject to Ax = b                                            (4.2.3.3)
g(x) = −Σ log(−g_i(x)) là hàm chắn logarit, với
        ∇g(x)  = −Σ ∇g_i(x)/g_i(x)
        ∇²g(x) =  Σ ∇g_i(x)∇g_i(x)ᵀ/g_i(x)² − Σ ∇²g_i(x)/g_i(x).
Nếu x*(τ) là nghiệm của P(τ) thì  f(x*(τ)) − f* ≤ m/τ          (4.2.3.6)
⇒ tiêu chuẩn dừng: m/τ < ε.

Thuật toán 4.2.4 (hàm chắn Newton)
Bước khởi tạo. Chọn x⁰ là điểm chấp nhận được chặt (Ax⁰ = b, g_i(x⁰) < 0),
               chọn τ > 0, chọn l > 1 (chẳng hạn l = 10).
Bước lặp thứ k.
  + Dùng Thuật toán 4.2.1 (Newton với điểm xuất phát chấp nhận được, Bài 16)
    giải bài toán (4.2.3.3) thu được nghiệm x*(τ).
  + Nếu m/τ < ε: Stop, x*(τ) là nghiệm gần đúng.
    Ngược lại đặt τ = lτ, x⁰ = x*(τ) và quay về bước lặp thứ k.

Chú ý (tìm điểm chấp nhận được chặt). Tìm một nghiệm của Ax = b, chẳng hạn
x_s = A⁺b (A⁺ là giả nghịch đảo Moore-Penrose). Đặt g₀ = max g_i(x_s).
Nếu g₀ < 0 thì x_s là điểm cần tìm. Nếu g₀ ≥ 0 xét bài toán tăng cường
        minimize δ   s.t.  Ax = b,  g_i(x) ≤ δ, i = 1..m              (4.2.3.7)
có điểm chấp nhận được chặt (δ⁰, x⁰) = (ĝ₀, x_s) với ĝ₀ > g₀. Giải (4.2.3.7)
(cũng bằng hàm chắn Newton). Nếu δ* < 0 thì x* là điểm chấp nhận được chặt
cần tìm; nếu δ* ≥ 0 thì bài toán không có điểm chấp nhận được chặt.
"""

import math
import numpy as np
import sympy as sp


def vt(x, nd=6):
    return "(" + "; ".join(f"{round(float(v), nd) + 0.0:g}" for v in x) + ")"


def argmin_t(dphi, mien_t):
    """t = argmin{F_τ(xᵏ + t dᵏ) : t ≥ 0}, tìm nghiệm φ'(t) = 0 bằng chia đôi."""
    if dphi(0.0) >= 0:
        return 0.0
    a, b = 0.0, 1.0
    while mien_t(b) and dphi(b) < 0:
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


class BaiToan:
    """Lưu f, g_i dưới dạng hàm số (tính đạo hàm bằng sympy)."""

    def __init__(self, f_expr, g_list, bien):
        self.n, self.m = len(bien), len(g_list)
        lam = lambda e: sp.lambdify([bien], e, "numpy")
        self.f = lam(f_expr)
        self.df = lam([sp.diff(f_expr, v) for v in bien])
        self.d2f = lam(sp.hessian(f_expr, bien))
        self.g = [lam(gi) for gi in g_list]
        self.dg = [lam([sp.diff(gi, v) for v in bien]) for gi in g_list]
        self.d2g = [lam(sp.hessian(gi, bien)) for gi in g_list]

    def gi(self, x):
        return np.array([float(g(x)) for g in self.g])

    def chap_nhan_chat(self, x):
        return np.all(self.gi(x) < 0)

    # F_τ(x) = τf(x) − Σ log(−g_i(x)), gradient và Hessian
    def grad_F(self, x, tau):
        gx = self.gi(x)
        G = tau * np.array(self.df(x), dtype=float)
        for i in range(self.m):
            G -= np.array(self.dg[i](x), dtype=float) / gx[i]
        return G

    def hess_F(self, x, tau):
        gx = self.gi(x)
        H = tau * np.array(self.d2f(x), dtype=float)
        for i in range(self.m):
            dgi = np.array(self.dg[i](x), dtype=float)
            H += np.outer(dgi, dgi) / gx[i] ** 2 - np.array(self.d2g[i](x), dtype=float) / gx[i]
        return H


def newton_4_2_1(bt, tau, A, b, x0, eps=1e-8, max_lap=100, dung_som=None):
    """Thuật toán 4.2.1 giải P(τ): min F_τ(x), Ax = b, xuất phát chấp nhận được."""
    x = np.array(x0, dtype=float)
    for k in range(max_lap):
        g, H = bt.grad_F(x, tau), bt.hess_F(x, tau)
        if A is None:                                   # không có ràng buộc đẳng thức
            lam = np.zeros(0)
            d = -np.linalg.solve(H, g)
        else:
            # Giải trực tiếp hệ (4.2.6):  [H  Aᵀ][dᵏ      ]   [−∇F_τ(xᵏ)]
            #                              [A  0 ][λ^{k+1} ] = [    0     ]
            # (tương đương công thức (4.2.7), nhưng vẫn dùng được khi H suy biến)
            p = A.shape[0]
            K = np.block([[H, A.T], [A, np.zeros((p, p))]])
            nghiem = np.linalg.solve(K, np.r_[-g, np.zeros(p)])
            d, lam = nghiem[:bt.n], nghiem[bt.n:]
        if d @ H @ d < 1e-14:          # giảm lượng Newton ≈ 0: x đã là x*(τ) (theo sai số máy)
            return x, k
        t = argmin_t(lambda s: bt.grad_F(x + s * d, tau) @ d,
                     lambda s: bt.chap_nhan_chat(x + s * d))
        x = x + t * d
        if dung_som is not None and dung_som(x):
            return x, k + 1
        r = bt.grad_F(x, tau) + (A.T @ lam if A is not None else 0)
        # dừng khi ‖∇F_τ(x^{k+1}) + Aᵀλ^{k+1}‖ < ε (chuẩn hóa theo τ)
        if np.linalg.norm(r) < eps * max(1.0, tau):
            return x, k + 1
    return x, max_lap


def ham_chan_newton(bt, A, b, x0, tau=1.0, l=10.0, eps=1e-6, in_bang=True, dung_som=None):
    x = np.array(x0, dtype=float)
    if in_bang:
        print(f"Bước khởi tạo: x⁰ = {vt(x)},  g(x⁰) = {vt(bt.gi(x))} < 0,  τ = {tau:g},  l = {l:g},  m = {bt.m}")
        print(f"\n{'k':>3} {'τ':>10} {'x*(τ)':>38} {'f(x*(τ))':>15} {'m/τ':>10} {'số bước Newton':>15}")
    k = 0
    while True:
        k += 1
        x, so_buoc = newton_4_2_1(bt, tau, A, b, x, dung_som=dung_som)
        if in_bang:
            print(f"{k:>3} {tau:>10.0e} {vt(x):>38} {float(bt.f(x)):>15.8f} {bt.m / tau:>10.1e} {so_buoc:>15}")
        if dung_som is not None and dung_som(x):
            return x
        if bt.m / tau < eps:
            if in_bang:
                print(f"m/τ = {bt.m / tau:.1e} < ε = {eps} ⇒ Stop.")
                print(f"Kết luận: x* ≈ {vt(x)},  f* ≈ {float(bt.f(x)):.6f}  (sai số f ≤ m/τ)")
            return x
        tau *= l


def tim_diem_chap_nhan_chat(g_list, bien, A, b):
    """Theo Chú ý của Thuật toán 4.2.4."""
    n = len(bien)
    x_s = np.linalg.pinv(A) @ b if A is not None else np.zeros(n)        # x_s = A⁺b
    bt = BaiToan(sp.Integer(0), g_list, bien)
    g0 = bt.gi(x_s).max()
    print(f"Tìm điểm chấp nhận được chặt: x_s = A⁺b = {vt(x_s)},  g₀ = max g_i(x_s) = {g0:.6f}")
    if g0 < 0:
        print("   g₀ < 0 ⇒ x_s là điểm chấp nhận được chặt.")
        return x_s
    print("   g₀ ≥ 0 ⇒ giải bài toán tăng cường (4.2.3.7): min δ, Ax = b, g_i(x) ≤ δ")
    delta = sp.Symbol("delta")
    bien_tc = list(bien) + [delta]
    bt_tc = BaiToan(delta, [gi - delta for gi in g_list], bien_tc)
    A_tc = None if A is None else np.hstack([A, np.zeros((A.shape[0], 1))])
    z0 = np.r_[x_s, g0 + 1.0]                                             # (x_s, ĝ₀), ĝ₀ = g₀ + 1
    print("   (biến của bài toán tăng cường là (x1, ..., xn, δ); hàm mục tiêu f = δ;"
          " dừng sớm khi δ < 0)")
    z = ham_chan_newton(bt_tc, A_tc, b, z0, tau=1.0, eps=1e-6,
                        dung_som=lambda z: z[-1] < -1e-3, in_bang=True)
    if z[-1] < 0:
        print(f"   δ = {z[-1]:.6f} < 0 ⇒ x⁰ = {vt(z[:-1])} là điểm chấp nhận được chặt.\n")
        return z[:-1]
    print("   δ* ≥ 0 ⇒ bài toán không có điểm chấp nhận được chặt.")
    return None


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    x1, x2, x3 = sp.symbols("x1 x2 x3")

    print("=" * 100)
    print("VÍ DỤ 1 (bài toán Ví dụ 4.3 trong slide, giải bằng hàm chắn Newton):")
    print("   minimize f(x) = 8x1² + 10x2² + 12x1x2 + 50x1 − 80x2")
    print("   g1 = x1 + x2 − 1 ≤ 0,  g2 = 8x1² + x2² − 2 ≤ 0,  g3 = −x1 ≤ 0,  g4 = −x2 ≤ 0")
    print("   (không có ràng buộc đẳng thức). Nghiệm đúng x* = (0; 1), f* = −70.")
    print("=" * 100)
    f = 8 * x1 ** 2 + 10 * x2 ** 2 + 12 * x1 * x2 + 50 * x1 - 80 * x2
    g = [x1 + x2 - 1, 8 * x1 ** 2 + x2 ** 2 - 2, -x1, -x2]
    print("F_τ(x) = τ·f(x) − log(1 − x1 − x2) − log(2 − 8x1² − x2²) − log(x1) − log(x2)")
    bt = BaiToan(f, g, [x1, x2])
    ham_chan_newton(bt, None, None, [0.1, 0.1], tau=1.0, l=10, eps=1e-6)

    print("\n" + "=" * 100)
    print("VÍ DỤ 2 (có ràng buộc đẳng thức, điểm xuất phát tìm theo Chú ý):")
    print("   minimize f(x) = (x1 − 1)² + (x2 − 2)² + (x3 − 3)²")
    print("   s.t.  x1 + x2 + x3 = 1,   x1 − x2 = 0.9,   g_i = −x_i ≤ 0 (i = 1, 2, 3)")
    print("=" * 100)
    f = (x1 - 1) ** 2 + (x2 - 2) ** 2 + (x3 - 3) ** 2
    g = [-x1, -x2, -x3]
    A = np.array([[1.0, 1, 1], [1, -1, 0]])
    b = np.array([1.0, 0.9])
    x0 = tim_diem_chap_nhan_chat(g, [x1, x2, x3], A, b)
    bt = BaiToan(f, g, [x1, x2, x3])
    ham_chan_newton(bt, A, b, x0, tau=1.0, l=10, eps=1e-6)


# ---------------------------------------------------------------------------
# NHẬP DỮ LIỆU TỪ BÀN PHÍM (có hướng dẫn từng bước)
# ---------------------------------------------------------------------------
HUONG_DAN = """\
BÀI TOÁN:  minimize f(x)  s.t.  g_i(x) ≤ 0 (i = 1..m),  Ax = b    (f, g_i lồi)
Chương trình sẽ hỏi lần lượt 6 bước; trước mỗi bước có khung giải thích cách xác định."""


def nhap_va_giai():
    import nhap_lieu as nl
    T = 6
    f_mau = "8x1^2 + 10x2^2 + 12x1x2 + 50x1 - 80x2"
    nl.buoc(1, T, "SỐ BIẾN n", *nl.GT_N_BIEN[:3], "Ví dụ: f(x1, x2)  ⇒  n = 2.")
    n = nl.doc_so_nguyen("Số biến n", 2)
    bien = nl.tao_bien(n)
    nl.buoc(2, T, "HÀM MỤC TIÊU f(x) (lồi)", *nl.GT_HAM, "Ví dụ: " + f_mau)
    f_bt = nl.doc_bieu_thuc("Hàm f(x) =", bien, f_mau if n == 2 else None, ten="f(x)")
    mau = nl.la_mau(f_bt, f_mau, bien)
    nl.buoc(3, T, "CÁC RÀNG BUỘC BẤT ĐẲNG THỨC g_i(x) ≤ 0 (tuyến tính hoặc phi tuyến)",
            "Mỗi dòng một ràng buộc, Enter trống để kết thúc; viết  vế trái <= vế phải  hoặc  >= .",
            "QUAN TRỌNG: điều kiện x_j ≥ 0 KHÔNG có sẵn - nếu đề có thì phải nhập: x1 >= 0, x2 >= 0, ...",
            "Ví dụ:  x1 + x2 − 1 ≤ 0  ⇒  x1 + x2 <= 1;   8x₁² + x₂² ≤ 2  ⇒  8x1^2 + x2^2 <= 2;   x1 >= 0",
            "m (số ràng buộc bất đẳng thức) dùng trong tiêu chuẩn dừng m/τ < ε được đếm tự động.")
    g = nl.doc_rang_buoc_phi_tuyen(bien, ["x1 + x2 <= 1", "8x1^2 + x2^2 <= 2", "x1 >= 0", "x2 >= 0"] if mau else [])
    if not g:
        print("⚠ Cần ít nhất một ràng buộc bất đẳng thức (nếu không có, dùng Bài 16).")
        return
    nl.buoc(4, T, "CÁC RÀNG BUỘC ĐẲNG THỨC Ax = b (có thể không có)",
            "Mỗi dòng một phương trình tuyến tính với dấu = , ví dụ:  x1 + x2 + x3 = 1",
            "Nếu đề không có ràng buộc đẳng thức: nhấn Enter trống ngay.")
    rb = nl.doc_he_rang_buoc_tuyen_tinh(n, None, [], cac_dau=("=",), kieu="float")
    A = np.array([a for a, _, _ in rb], dtype=float) if rb else None
    b = np.array([bi for _, _, bi in rb], dtype=float) if rb else None
    print(f"\nBài toán:  minimize f(x) = {nl.dang_toan(f_bt)}")
    for i, gi in enumerate(g, 1):
        print(f"           g{i}(x) = {nl.dang_toan(gi)} ≤ 0")
    for a, _, bi in rb:
        print(f"           {nl.bieu_thuc_tuyen_tinh(a)} = {nl.ps(bi)}")
    nl.buoc(5, T, "ĐIỂM CHẤP NHẬN ĐƯỢC CHẶT x⁰",
            "x⁰ phải thỏa CHẶT: g_i(x⁰) < 0 với mọi i (không được bằng 0) và Ax⁰ = b.",
            "Ví dụ: với x1 ≥ 0, x2 ≥ 0, x1 + x2 ≤ 1 thì x⁰ = (0.1; 0.1) được, còn (0; 0) KHÔNG được.",
            "Nhấn Enter trống: chương trình tự tìm (x_s = A⁺b, nếu chưa chặt thì giải bài toán tăng cường",
            "min δ s.t. g_i(x) ≤ δ, Ax = b - theo Chú ý của Thuật toán 4.2.4).")
    s = nl.hoi(f"Điểm chấp nhận được chặt x⁰ ({n} số; Enter = tự tìm)", "0.1 0.1" if mau else "")
    if s:
        x0 = np.array([nl._so(t, "float") for t in s.replace(",", " ").split()])
        bt0 = BaiToan(sp.Integer(0), g, bien)
        if len(x0) != n or not bt0.chap_nhan_chat(x0) or (A is not None and np.linalg.norm(A @ x0 - b) > 1e-9):
            print("   ⚠ x⁰ không chấp nhận được chặt ⇒ tự tìm theo Chú ý.")
            s = ""
    if not s:
        x0 = tim_diem_chap_nhan_chat(g, bien, A, b)
        if x0 is None:
            return
    nl.buoc(6, T, "THAM SỐ τ, l, ε CỦA PHƯƠNG PHÁP HÀM CHẮN",
            "τ > 0: tham số ban đầu của hàm F_τ(x) = τf(x) − Σ log(−g_i(x)) (thường 1, hoặc τ = m).",
            "l > 1: hệ số tăng τ := l·τ sau mỗi vòng (thường 10 ... 20).",
            "ε: dừng khi m/τ < ε (vì f(x*(τ)) − f* ≤ m/τ). Thường 1e-6.")
    tau = nl.doc_so("τ ban đầu", 1, dieu_kien=lambda v: v > 0, bao_loi="cần τ > 0")
    l = nl.doc_so("Hệ số tăng l", 10, dieu_kien=lambda v: v > 1, bao_loi="cần l > 1")
    eps = nl.doc_so("Sai số ε", "1e-6", dieu_kien=lambda v: v > 0, bao_loi="cần ε > 0")
    ham_chan_newton(BaiToan(f_bt, g, bien), A, b, x0, tau=tau, l=l, eps=eps)


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 17. THUẬT TOÁN HÀM CHẮN NEWTON GIẢI QUY HOẠCH LỒI TỔNG QUÁT", vi_du_mau, nhap_va_giai, HUONG_DAN)
