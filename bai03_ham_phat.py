"""
BÀI 3. PHƯƠNG PHÁP HÀM PHẠT (PHƯƠNG PHÁP M) GIẢI QHTT DẠNG CHÍNH TẮC
(Theo slide "Quy hoạch tuyến tính - Phương pháp hàm phạt")

Bài toán xuất phát (1.25):
        Σ c_j x_j → min,   Σ a_ij x_j = b_i (i = 1..m),   x_j ≥ 0,
với giả thiết (1.26): b_i ≥ 0.

Bài toán M (1.28):
        Σ_{j=1}^{n} c_j x_j + M Σ_{i=1}^{m} x_{n+i} → min
        Σ_{j=1}^{n} a_ij x_j + x_{n+i} = b_i ,  i = 1..m
        x_j ≥ 0 ,  j = 1..n+m
  M là số dương vô cùng lớn, x_{n+i} là các biến giả.

Áp dụng thuật toán đơn hình cho (1.28), bắt đầu từ PACB
(x_j = 0, j = 1..n ; x_{n+i} = b_i, i = 1..m) với cơ sở là ma trận đơn vị.
Ước lượng được viết dưới dạng   Δ_j = α_j + β_j·M .
Trong bảng đơn hình dòng ước lượng tách làm 2 dòng: một dòng chứa α_j
và một dòng chứa β_j (hệ số của M). Quy tắc so sánh:
        Δ_p > Δ_q  ⇔  β_p > β_q  hoặc  (β_p = β_q và α_p > α_q)
        Δ_j > 0    ⇔  β_j > 0    hoặc  (β_j = 0 và α_j > 0)

Kết thúc thuật toán giải (1.28) có 3 khả năng:
 (i)   Thu được PATƯ (x*, x_u*) với x_u* = 0  ⇒ x* là PATƯ của bài toán xuất phát.
 (ii)  Thu được PATƯ (x*, x_u*) với x_u* ≠ 0 ⇒ bài toán xuất phát không có PA.
 (iii) Phát hiện hàm mục tiêu không bị chặn dưới ⇒ nếu bài toán xuất phát
       có PA thì nó cũng có hàm mục tiêu không bị chặn dưới.
"""

from fractions import Fraction as Fr


def ps(x):
    x = Fr(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def ps_M(a, b):
    """In số dạng α + βM."""
    if b == 0:
        return ps(a)
    m = ("" if abs(b) == 1 else ps(abs(b))) + "M"
    if a == 0:
        return ("-" if b < 0 else "") + m
    return f"{ps(a)}{'+' if b > 0 else '-'}{m}"


def bieu_thuc(he_so, ten):
    """Viết Σ a_j x_j dạng đẹp: −3x1 + x2 + 3x3 − x4"""
    s = ""
    for a, t in zip(he_so, ten):
        a = Fr(a)
        if a != 0:
            s += (" − " if a < 0 else " + ") + ("" if abs(a) == 1 else ps(abs(a))) + t
    s = s.strip()
    return s[2:] if s.startswith("+ ") else "−" + s[2:]


def duong(d):
    """Δ = (α, β) > 0 ?"""
    a, b = d
    return b > 0 or (b == 0 and a > 0)


def in_bang(ten, cM, ten_bien, J, Z, xJ, alpha, beta, Fa, Fb, pivot=None, theta=None):
    n = len(cM)
    w = 8
    print(f"\n{ten}")
    td = f"{'B':>{w}}{'cJ':>{w}}{'xJ':>{w}}" + "".join(f"{ps_M(*v):>{w}}" for v in cM)
    if theta is not None:
        td += f"{'hJ':>{w}}"
    print(td)
    print(f"{'':>{3 * w}}" + "".join(f"{t:>{w}}" for t in ten_bien))
    print("-" * (w * (n + 4)))
    for i, j in enumerate(J):
        h = f"{'A' + str(j + 1):>{w}}{ps_M(*cM[j]):>{w}}{ps(xJ[i]):>{w}}"
        for k in range(n):
            s = ps(Z[i][k])
            if pivot == (i, k):
                s = f"[{s}]"
            h += f"{s:>{w}}"
        if theta is not None:
            h += f"{(ps(theta[i]) if theta[i] is not None else '-'):>{w}}"
        print(h)
    print("-" * (w * (n + 4)))
    print(f"{'Δk: α':>{2 * w}}{ps(Fa):>{w}}" + "".join(f"{ps(v):>{w}}" for v in alpha))
    print(f"{'M':>{2 * w}}{ps(Fb):>{w}}" + "".join(f"{ps(v):>{w}}" for v in beta))


def ham_phat(c, A, b, max_lap=50):
    m, n = len(A), len(c)
    A = [[Fr(v) for v in r] for r in A]
    b = [Fr(v) for v in b]
    for i in range(m):
        if b[i] < 0:
            A[i] = [-v for v in A[i]]
            b[i] = -b[i]
    # Hệ số dạng (α, β): c_j = (c_j, 0) với biến thật, (0, 1) = M với biến giả
    cM = [(Fr(v), Fr(0)) for v in c] + [(Fr(0), Fr(1))] * m
    ten_bien = [f"A{j + 1}" for j in range(n + m)]
    Z = [A[i] + [Fr(1) if k == i else Fr(0) for k in range(m)] for i in range(m)]
    J = [n + i for i in range(m)]
    xJ = b[:]
    N = n + m

    print("Lập bài toán M:")
    print("  F(x) = " + bieu_thuc(c, [f"x{j + 1}" for j in range(n)])
          + " + M(" + " + ".join(f"x{n + i + 1}" for i in range(m)) + ") → min")
    print(f"  Cơ sở chấp nhận được xuất phát B = ({', '.join('A' + str(j + 1) for j in J)})")

    for k in range(1, max_lap + 1):
        # f = Σ c_j x_j = Fa + Fb·M ;  Δ_s = Σ c_j z_js − c_s = α_s + β_s·M
        Fa = sum(cM[J[i]][0] * xJ[i] for i in range(m))
        Fb = sum(cM[J[i]][1] * xJ[i] for i in range(m))
        alpha = [sum(cM[J[i]][0] * Z[i][s] for i in range(m)) - cM[s][0] for s in range(N)]
        beta = [sum(cM[J[i]][1] * Z[i][s] for i in range(m)) - cM[s][1] for s in range(N)]
        delta = list(zip(alpha, beta))

        if not any(duong(d) for d in delta):
            in_bang(f"Bảng {k}", cM, ten_bien, J, Z, xJ, alpha, beta, Fa, Fb)
            print("Δ_j ≤ 0 với mọi j ⇒ đã thu được PATƯ của bài toán M.")
            x = [Fr(0)] * N
            for i, j in enumerate(J):
                x[j] = xJ[i]
            xu = x[n:]
            if any(v != 0 for v in xu):
                print("Khả năng (ii): x_u* ≠ 0 ⇒ bài toán xuất phát KHÔNG có phương án.")
                return None, None
            xs = x[:n]
            F = sum(Fr(c[j]) * xs[j] for j in range(n))
            print("Khả năng (i): x_u* = 0 ⇒ PATƯ của bài toán xuất phát:")
            print("   x* = (" + ", ".join(ps(v) for v in xs) + "),   F* = " + ps(F))
            return xs, F

        for s in range(N):
            if duong(delta[s]) and all(Z[i][s] <= 0 for i in range(m)):
                in_bang(f"Bảng {k}", cM, ten_bien, J, Z, xJ, alpha, beta, Fa, Fb)
                print(f"Khả năng (iii): Δ_{s + 1} > 0 mà mọi z_i{s + 1} ≤ 0 ⇒ hàm mục tiêu không bị chặn dưới.")
                return None, None

        # Chọn cột xoay: Δ_s lớn nhất theo quy tắc so sánh (β trước, α sau)
        s = max(range(N), key=lambda t: (beta[t], alpha[t]))
        theta = [xJ[i] / Z[i][s] if Z[i][s] > 0 else None for i in range(m)]
        r = min((i for i in range(m) if theta[i] is not None), key=lambda i: theta[i])
        in_bang(f"Bảng {k}", cM, ten_bien, J, Z, xJ, alpha, beta, Fa, Fb, pivot=(r, s), theta=theta)
        print(f"Δ_s lớn nhất tại A{s + 1} (= {ps_M(alpha[s], beta[s])}) ⇒ đưa A{s + 1} vào cơ sở; "
              f"h_r = min = {ps(theta[r])} ⇒ loại A{J[r] + 1}.")
        # Biến đổi bảng
        pt = Z[r][s]
        Z[r] = [v / pt for v in Z[r]]
        xJ[r] /= pt
        for i in range(m):
            if i != r and Z[i][s] != 0:
                h = Z[i][s]
                Z[i] = [Z[i][t] - h * Z[r][t] for t in range(N)]
                xJ[i] -= h * xJ[r]
        J[r] = s
    return None, None


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    print("=" * 78)
    print("VÍ DỤ 1 (Thí dụ 2.4 trong slide):")
    print("  F(x) = −3x1 + x2 + 3x3 − x4 → min")
    print("   x1 + 2x2 − x3 + x4 = 2")
    print("  2x1       − x3 − x4 = 6")
    print("   x1 −  x2      − x4 = 9")
    print("  xj ≥ 0, j = 1..4")
    print("=" * 78)
    ham_phat(c=[-3, 1, 3, -1],
             A=[[1, 2, -1, 1], [2, 0, -1, -1], [1, -1, 0, -1]],
             b=[2, 6, 9])

    print("\n" + "=" * 78)
    print("VÍ DỤ 2 (Ví dụ 15 - giải lại bằng phương pháp M để so sánh với hai pha):")
    print("  f(x) = −3x1 + x2 + 3x3 − x4 → min")
    print("  x1 + 2x2 − x3 + x4 = 2;  2x1 − 6x2 + 3x3 + 3x4 = 9;  x1 − x2 + x3 − x4 = 6")
    print("=" * 78)
    ham_phat(c=[-3, 1, 3, -1],
             A=[[1, 2, -1, 1], [2, -6, 3, 3], [1, -1, 1, -1]],
             b=[2, 9, 6])


# ---------------------------------------------------------------------------
# NHẬP DỮ LIỆU TỪ BÀN PHÍM (có hướng dẫn từng bước)
# ---------------------------------------------------------------------------
HUONG_DAN = """\
BÀI TOÁN QHTT:  f(x) = c1x1 + ... + cnxn → min (max)
                ai1x1 + ... + ainxn  (≤ / = / ≥)  bi ,  i = 1..m
                xj ≥ 0 ,  j = 1..n
Chương trình sẽ hỏi lần lượt 5 bước; trước mỗi bước có khung giải thích cách xác định."""


def nhap_va_giai():
    import nhap_lieu as nl
    T = 5
    nl.buoc(1, T, "SỐ BIẾN n", *nl.GT_N_BIEN[:3],
            "Ví dụ: đề có các biến x1, x2, x3, x4  ⇒  n = 4.")
    n = nl.doc_so_nguyen("Số biến n", 4)

    nl.buoc(2, T, "SỐ RÀNG BUỘC m",
            "m = số ràng buộc CHUNG = số dòng ràng buộc có dấu ≤, = hoặc ≥ chứa các biến.",
            "KHÔNG đếm các điều kiện dấu xj ≥ 0 (chương trình đã mặc định mọi xj ≥ 0).",
            "Dòng chỉ có một biến như x1 ≤ 4 hoặc x2 ≥ 2 vẫn là ràng buộc chung ⇒ có đếm.",
            "Ví dụ:   x1 + 2x2 − x3 + x4 = 2      ← 1",
            "        2x1 − 6x2 + 3x3 + 3x4 = 9    ← 2",
            "          x1 − x2 + x3 − x4 = 6      ← 3",
            "          xj ≥ 0                     ← không đếm      ⇒  m = 3")
    m = nl.doc_so_nguyen("Số ràng buộc m", 3)

    nl.buoc(3, T, "LOẠI BÀI TOÁN",
            "Xem cuối hàm mục tiêu trong đề: '→ min' (cực tiểu chi phí...) chọn 1;",
            "'→ max' (cực đại lợi nhuận...) chọn 2. Bài max được giải qua min(−f) rồi đổi dấu.")
    loai = "max" if nl.chon("Loại bài toán", ["f(x) → min", "f(x) → max"], "1") == 2 else "min"

    nl.buoc(4, T, "HÀM MỤC TIÊU f(x)",
            "Cách 1 - viết biểu thức:   -3x1 + x2 + 3x3 - x4",
            "Cách 2 - viết dãy n hệ số c1 c2 ... cn theo thứ tự x1..xn (biến vắng mặt ghi 0):",
            "         -3 1 3 -1",
            "Phân số viết 1/2; số thập phân dùng dấu CHẤM (0.5).")
    mau_c = "-3x1 + x2 + 3x3 - x4" if n == 4 else None
    c = nl.doc_ham_tuyen_tinh("Hàm mục tiêu f(x) =", n, mau_c)
    la_mau = mau_c is not None and c == nl.he_so_tuyen_tinh(mau_c, n)

    nl.buoc(5, T, f"CÁC RÀNG BUỘC (nhập {m} dòng, mỗi dòng một ràng buộc)",
            "Mỗi dòng gồm: vế trái  dấu  vế phải.  Dấu gõ là  <=  (≤),  >=  (≥),  =",
            "Cách 1 - biểu thức:  x1 + 2x2 - x3 + x4 = 2      (hằng số ở vế trái tự chuyển sang vế phải)",
            "Cách 2 - hệ số:      1 2 -1 1 = 2                (đủ n hệ số, biến vắng mặt ghi 0)",
            "KHÔNG nhập các dòng xj ≥ 0. Ràng buộc ≤ / ≥ sẽ được tự thêm biến bù về dạng chính tắc.")
    mau = ["x1 + 2x2 - x3 + x4 = 2", "2x1 - x3 - x4 = 6", "x1 - x2 - x4 = 9"] if la_mau and m == 3 else []
    rb = nl.doc_he_rang_buoc_tuyen_tinh(n, m, mau)
    print("\nBài toán đã nhập:")
    nl.in_qhtt(c, rb, loai)
    c2, A, b, _ = nl.chuyen_chinh_tac(c, rb, loai=loai)
    for i in range(len(b)):                      # bảo đảm b ≥ 0
        if b[i] < 0:
            A[i] = [-v for v in A[i]]
            b[i] = -b[i]
            print(f"Nhân hai vế ràng buộc {i + 1} với −1 để b_{i + 1} ≥ 0.")
    if loai == "max":
        print("Bài toán max ⇒ giải  g(x) = −f(x) → min.")
        c2 = [-v for v in c2]
    x, fx = ham_phat(c2, A, b)
    if x is not None:
        print("\nKẾT LUẬN cho bài toán đã nhập:  x* = (" + "; ".join(ps(v) for v in x[:n]) + "),  "
              + ("fmax = " + ps(-fx) if loai == "max" else "fmin = " + ps(fx)))


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 3. PHƯƠNG PHÁP HÀM PHẠT (PHƯƠNG PHÁP M)", vi_du_mau, nhap_va_giai, HUONG_DAN)
