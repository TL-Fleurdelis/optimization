"""
BÀI 2. THUẬT TOÁN ĐƠN HÌNH HAI PHA GIẢI BÀI TOÁN QHTT DẠNG CHÍNH TẮC
(Theo slide "Quy hoạch tuyến tính", mục 2.3 - Vấn đề tìm PACB xuất phát)

Bài toán gốc (P₀) dạng chính tắc (giả thiết b ≥ 0, nếu b_i < 0 thì nhân
hai vế của phương trình i với −1):
        f(x) = Σ c_j x_j → min
        Σ a_ij x_j = b_i ,  i = 1..m
        x_j ≥ 0 ,           j = 1..n

PHA 1. Giải bài toán phụ (P):
        P = Σ u_i → min
        Σ a_ij x_j + u_i = b_i ,  i = 1..m
        x_j ≥ 0, u_i ≥ 0
  (Chỉ cộng biến giả u_i vào những phương trình cần thiết để ma trận
   điều kiện có đủ m vector đơn vị.)
  Bài toán (P) có dạng chuẩn nên có ngay PACB ban đầu; P bị chặn dưới
  bởi 0 nên (P) chắc chắn có lời giải. Kết quả:
   + Nếu ∃ u*_i ≠ 0 trong PATƯ   ⇒ bài toán ban đầu không có phương án.
   + Nếu mọi u*_i = 0 và cơ sở chỉ gồm các x_j ⇒ đây là PACB xuất phát
     để bắt đầu Pha 2.
   + Nếu mọi u*_i = 0 nhưng trong cơ sở còn u_i ⇒ phải đưa các u_i ra
     khỏi cơ sở (xoay tại phần tử z_ij ≠ 0 với x_j ngoài cơ sở; nếu cả
     hàng bằng 0 thì ràng buộc đó thừa, bỏ đi).

PHA 2. Từ bảng cuối của Pha 1, bỏ các cột biến giả, thay hệ số hàm mục
tiêu bằng c_j của bài toán ban đầu, tính lại Δ_j và tiếp tục thuật toán
đơn hình (Bước 2 → Bước 6 như Bài 1).
"""

from fractions import Fraction as Fr


def ps(x):
    x = Fr(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def bieu_thuc(he_so, ten):
    """Viết Σ a_j x_j dạng đẹp: x1 + 2x2 − x3 ..."""
    s = ""
    for a, t in zip(he_so, ten):
        a = Fr(a)
        if a == 0:
            continue
        dau = " − " if a < 0 else " + "
        hs = "" if abs(a) == 1 else ps(abs(a))
        s += dau + hs + t
    s = s.strip()
    return s[2:] if s.startswith("+ ") else ("−" + s[2:] if s.startswith("− ") else s)


def in_bang(ten, c, ten_bien, J, Z, xJ, delta, f, pivot=None, theta=None, ten_f="f(x)"):
    n = len(c)
    w = 8
    print(f"\n{ten}")
    td = f"{'Hs':>{w}}{'J':>{w}}{'PA':>{w}}" + "".join(f"{ps(v):>{w}}" for v in c)
    if theta is not None:
        td += f"{'θ':>{w}}"
    print(td)
    print(f"{'':>{3 * w}}" + "".join(f"{t:>{w}}" for t in ten_bien))
    print("-" * (w * (n + 4)))
    for i, j in enumerate(J):
        h = f"{ps(c[j]):>{w}}{ten_bien[j]:>{w}}{ps(xJ[i]):>{w}}"
        for k in range(n):
            s = ps(Z[i][k])
            if pivot == (i, k):
                s = f"({s})"
            h += f"{s:>{w}}"
        if theta is not None:
            h += f"{(ps(theta[i]) if theta[i] is not None else '-'):>{w}}"
        print(h)
    print("-" * (w * (n + 4)))
    print(f"{ten_f:>{2 * w}}{ps(f):>{w}}" + "".join(f"{ps(d):>{w}}" for d in delta) + "   ← Δ_j")


def xoay(Z, xJ, J, r, s):
    """Bước 5-6: đưa biến s vào cơ sở thay biến ở hàng r, biến đổi bảng
    (hàng xoay chia phần tử xoay, các hàng khác theo quy tắc hình chữ nhật)."""
    pt = Z[r][s]
    Z[r] = [v / pt for v in Z[r]]
    xJ[r] = xJ[r] / pt
    for i in range(len(J)):
        if i != r and Z[i][s] != 0:
            h = Z[i][s]
            Z[i] = [Z[i][t] - h * Z[r][t] for t in range(len(Z[r]))]
            xJ[i] -= h * xJ[r]
    J[r] = s


def lap_don_hinh(c, ten_bien, J, Z, xJ, ten_pha, ten_f, so_bang=1, max_lap=50):
    """Thực hiện các Bước 2 → 6 của thuật toán đơn hình trên bảng (J, Z, xJ)."""
    n = len(c)
    for _ in range(max_lap):
        f = sum(c[J[i]] * xJ[i] for i in range(len(J)))
        delta = [sum(c[J[i]] * Z[i][s] for i in range(len(J))) - c[s] for s in range(n)]
        # Bước 2: dấu hiệu tối ưu
        if all(d <= 0 for d in delta):
            in_bang(f"{ten_pha} - Bảng B{so_bang}", c, ten_bien, J, Z, xJ, delta, f, ten_f=ten_f)
            print("Bước 2: Δ_j ≤ 0 ∀j ⇒ phương án hiện tại là tối ưu.")
            return "toi_uu", so_bang
        # Bước 3: tính không giải được
        for s in range(n):
            if delta[s] > 0 and all(Z[i][s] <= 0 for i in range(len(J))):
                in_bang(f"{ten_pha} - Bảng B{so_bang}", c, ten_bien, J, Z, xJ, delta, f, ten_f=ten_f)
                print(f"Bước 3: Δ_{ten_bien[s]} > 0 và z_j,{ten_bien[s]} ≤ 0 ∀j ⇒ hàm mục tiêu không bị chặn.")
                return "khong_bi_chan", so_bang
        # Bước 4: chọn cột xoay, hàng xoay - quy tắc Bland (chống xoay vòng)
        #   + biến vào: chỉ số NHỎ NHẤT trong các Δ_k > 0
        #   + biến ra : nếu nhiều hàng cùng θ₀, chọn hàng có biến cơ sở chỉ số NHỎ NHẤT
        s = min(t for t in range(n) if delta[t] > 0)
        theta = [xJ[i] / Z[i][s] if Z[i][s] > 0 else None for i in range(len(J))]
        theta0 = min(t for t in theta if t is not None)
        r = min((i for i in range(len(J)) if theta[i] == theta0), key=lambda i: J[i])
        in_bang(f"{ten_pha} - Bảng B{so_bang}", c, ten_bien, J, Z, xJ, delta, f,
                pivot=(r, s), theta=theta, ten_f=ten_f)
        print(f"Bước 4 (Bland): {ten_bien[s]} là biến chỉ số nhỏ nhất có Δ > 0 ⇒ đưa {ten_bien[s]} vào cơ sở; "
              f"θ₀ = {ps(theta0)} ⇒ loại {ten_bien[J[r]]}.")
        # Bước 5, 6
        xoay(Z, xJ, J, r, s)
        so_bang += 1
    return "qua_so_lap", so_bang


def don_hinh_hai_pha(c, A, b):
    m, n = len(A), len(c)
    A = [[Fr(v) for v in row] for row in A]
    b = [Fr(v) for v in b]
    c = [Fr(v) for v in c]
    # Đảm bảo b ≥ 0
    for i in range(m):
        if b[i] < 0:
            A[i] = [-v for v in A[i]]
            b[i] = -b[i]
            print(f"Nhân phương trình {i + 1} với −1 để b_{i + 1} ≥ 0.")

    # Tìm các cột đơn vị sẵn có; chỉ thêm biến giả cho các hàng còn thiếu
    J = [None] * m
    for j in range(n):
        cot = [A[i][j] for i in range(m)]
        if sorted(cot) == [0] * (m - 1) + [1]:
            i = cot.index(1)
            if J[i] is None:
                J[i] = j
    ten_bien = [f"x{j + 1}" for j in range(n)]
    Z = [row[:] for row in A]
    so_gia = 0
    for i in range(m):
        if J[i] is None:
            for row_k in range(m):
                Z[row_k].append(Fr(1) if row_k == i else Fr(0))
            ten_bien.append(f"u{n + so_gia + 1}")
            J[i] = n + so_gia
            so_gia += 1
    xJ = b[:]
    N = n + so_gia

    # =================== PHA 1 ===================
    print("\n" + "#" * 30 + "  PHA 1  " + "#" * 30)
    if so_gia == 0:
        print("Bài toán đã có dạng chuẩn, bỏ qua Pha 1.")
    else:
        gia = [ten_bien[j] for j in range(n, N)]
        print("Bài toán phụ P = " + " + ".join(gia) + " → min")
        for i in range(m):
            vt = bieu_thuc(A[i], [f"x{j + 1}" for j in range(n)])
            if J[i] >= n:
                vt += f" + {ten_bien[J[i]]}"
            print(f"   {vt} = {ps(b[i])}")
        cP = [Fr(0)] * n + [Fr(1)] * so_gia
        X0 = [Fr(0)] * N
        for i, j in enumerate(J):
            X0[j] = xJ[i]
        print("PACB của P: X⁰ = (" + "; ".join(ps(v) for v in X0) + ")")
        tt, sb = lap_don_hinh(cP, ten_bien, J, Z, xJ, "Pha 1", "P")
        P_opt = sum(cP[J[i]] * xJ[i] for i in range(m))
        if P_opt > 0:
            print(f"\nKết luận Pha 1: P* = {ps(P_opt)} > 0, tồn tại u*_i ≠ 0 "
                  "⇒ bài toán ban đầu KHÔNG có phương án.")
            return None, None
        # Đưa các biến giả còn lại (ở mức 0) ra khỏi cơ sở
        i = 0
        while i < len(J):
            if J[i] >= n:
                s = next((j for j in range(n) if j not in J and Z[i][j] != 0), None)
                if s is None:
                    print(f"Hàng của {ten_bien[J[i]]} toàn 0 trên các cột x ⇒ ràng buộc thừa, bỏ hàng này.")
                    del J[i], Z[i], xJ[i]
                    continue
                print(f"{ten_bien[J[i]]} = 0 còn trong cơ sở ⇒ xoay tại cột {ten_bien[s]} để loại nó.")
                xoay(Z, xJ, J, i, s)
            i += 1
        x_pha1 = [Fr(0)] * n
        for i, j in enumerate(J):
            x_pha1[j] = xJ[i]
        print("\nKết luận Pha 1: mọi u*_i = 0. PACB xuất phát của bài toán ban đầu:")
        print("   X = (" + "; ".join(ps(v) for v in x_pha1) + "),  J = {"
              + "; ".join(str(j + 1) for j in J) + "}")

    # =================== PHA 2 ===================
    print("\n" + "#" * 30 + "  PHA 2  " + "#" * 30)
    print("Bỏ các cột biến giả, xét lại bài toán ban đầu với hàm mục tiêu f(x).")
    Z = [row[:n] for row in Z]
    ten_bien = ten_bien[:n]
    tt, _ = lap_don_hinh(c, ten_bien, J, Z, xJ, "Pha 2", "f(x)")
    if tt != "toi_uu":
        return None, None
    x = [Fr(0)] * n
    for i, j in enumerate(J):
        x[j] = xJ[i]
    fx = sum(c[j] * x[j] for j in range(n))
    print("\nVậy PATƯ X* = (" + "; ".join(ps(v) for v in x) + ")  và  fmin = " + ps(fx))
    return x, fx


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    print("=" * 78)
    print("VÍ DỤ 1 (Ví dụ 15 trong slide):")
    print("  f(x) = −3x1 + x2 + 3x3 − x4 → min")
    print("  x1 + 2x2 −  x3 +  x4 = 2")
    print(" 2x1 − 6x2 + 3x3 + 3x4 = 9")
    print("  x1 −  x2 +  x3 −  x4 = 6")
    print("  xj ≥ 0 (j = 1..4)")
    print("=" * 78)
    don_hinh_hai_pha(c=[-3, 1, 3, -1],
                     A=[[1, 2, -1, 1], [2, -6, 3, 3], [1, -1, 1, -1]],
                     b=[2, 9, 6])

    print("\n" + "=" * 78)
    print("VÍ DỤ 2 (bài toán vô nghiệm - minh họa trường hợp P* > 0):")
    print("  f(x) = x1 + x2 → min,   x1 + x2 = 1,   x1 + x2 = 3,   x ≥ 0")
    print("=" * 78)
    don_hinh_hai_pha(c=[1, 1], A=[[1, 1], [1, 1]], b=[1, 3])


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
    mau = ["x1 + 2x2 - x3 + x4 = 2", "2x1 - 6x2 + 3x3 + 3x4 = 9", "x1 - x2 + x3 - x4 = 6"] if la_mau and m == 3 else []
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
    x, fx = don_hinh_hai_pha(c2, A, b)
    if x is not None:
        print("\nKẾT LUẬN cho bài toán đã nhập:  x* = (" + "; ".join(ps(v) for v in x[:n]) + "),  "
              + ("fmax = " + ps(-fx) if loai == "max" else "fmin = " + ps(fx)))


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 2. THUẬT TOÁN ĐƠN HÌNH HAI PHA", vi_du_mau, nhap_va_giai, HUONG_DAN)