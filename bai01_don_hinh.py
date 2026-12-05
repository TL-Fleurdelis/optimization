"""
BÀI 1. THUẬT TOÁN ĐƠN HÌNH GIẢI BÀI TOÁN QHTT DẠNG CHÍNH TẮC
(Theo slide "Quy hoạch tuyến tính", mục 2.2 - Phương pháp đơn hình)

Bài toán QHTT dạng chính tắc:
        f(X) = Σ c_j x_j  → min
        Σ a_ij x_j = b_i ,   i = 1..m
        x_j ≥ 0 ,            j = 1..n

Giả thiết: bài toán không suy biến, rank(A) = m, đã biết một PACB X⁰
với cơ sở J(X⁰) = {j : x⁰_j > 0}.

Các bước của thuật toán đơn hình (đúng như giáo trình):
  Bước 1. Lập bảng đơn hình: với cơ sở J, biểu diễn A_s = Σ_{j∈J} z_js A_j
          và tính ước lượng  Δ_s = Σ_{j∈J} c_j z_js − c_s .
  Bước 2. Kiểm tra dấu hiệu tối ưu: nếu Δ_s ≤ 0 ∀s thì X⁰ là PATƯ.
  Bước 3. Kiểm tra tính không giải được: nếu ∃ Δ_s > 0 mà z_js ≤ 0 ∀j
          thì bài toán không có PATƯ (f không bị chặn dưới).
  Bước 4. Cải tiến phương án:
          a) Chọn vector đưa vào cơ sở:  Δ_s = max{Δ_k : Δ_k > 0}
          b) Chọn vector loại khỏi cơ sở:
             θ₀ = min{ x_j / z_js : z_js > 0, j ∈ J } = x_r / z_rs
             Phần tử z_rs gọi là phần tử xoay.
  Bước 5. Biến đổi bảng: thay biến cơ sở x_r bằng x_s, thay c_r bằng c_s.
  Bước 6. Biến đổi toàn bộ bảng:
          + Hàng xoay chia cho phần tử xoay;
          + Các phần tử khác tính theo công thức hình chữ nhật:
              z'_ij = z_ij − z_is · z_rj / z_rs .
          Quay lại Bước 2.

Chương trình dùng phân số (fractions.Fraction) để bảng đơn hình
hiển thị giống hệt giáo trình (1/2, 3/2, ...).
"""

from fractions import Fraction as Fr


# ---------------------------------------------------------------------------
# Các hàm tiện ích in bảng
# ---------------------------------------------------------------------------
def ps(x):
    """Đổi số sang chuỗi phân số gọn."""
    x = Fr(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def in_bang_don_hinh(ten, c, J, Z, xJ, delta, f, pivot=None, theta=None, ten_f="f(x)"):
    """In bảng đơn hình theo mẫu giáo trình:
       | Hệ số cJ | Cơ sở J | Phương án xJ | x1 ... xn | θ |
       hàng cuối: f(x) và các ước lượng Δ_j
    """
    n = len(c)
    w = 8
    print(f"\n{ten}")
    tieu_de = f"{'cJ':>{w}}{'J':>{w}}{'xJ':>{w}}" + "".join(f"{ps(cj):>{w}}" for cj in c)
    if theta is not None:
        tieu_de += f"{'θ':>{w}}"
    print(tieu_de)
    print(f"{'':>{3 * w}}" + "".join(f"{'x' + str(j + 1):>{w}}" for j in range(n)))
    print("-" * (w * (n + 4)))
    for i, j in enumerate(J):
        hang = f"{ps(c[j]):>{w}}{'x' + str(j + 1):>{w}}{ps(xJ[i]):>{w}}"
        for k in range(n):
            s = ps(Z[i][k])
            if pivot is not None and (i, k) == pivot:
                s = f"[{s}]"
            hang += f"{s:>{w}}"
        if theta is not None:
            hang += f"{(ps(theta[i]) if theta[i] is not None else '-'):>{w}}"
        print(hang)
    print("-" * (w * (n + 4)))
    print(f"{ten_f:>{2 * w}}{ps(f):>{w}}" + "".join(f"{ps(d):>{w}}" for d in delta) + "   ← Δ_j")


# ---------------------------------------------------------------------------
# Chuyển cơ sở J về cơ sở đơn vị (như Ví dụ 12 trong slide)
# ---------------------------------------------------------------------------
def dua_ve_co_so_don_vi(A, b, J):
    """Biến đổi ma trận mở rộng [A | b] để các cột thuộc J trở thành
    các vector đơn vị (phép khử Gauss-Jordan). Kết quả chính là ma trận
    hệ số Z = B⁻¹A và phương án xJ = B⁻¹b trong bảng đơn hình đầu tiên."""
    m = len(A)
    M = [list(map(Fr, A[i])) + [Fr(b[i])] for i in range(m)]
    for i, j in enumerate(J):
        # chọn hàng có phần tử khác 0 ở cột j
        r = next(k for k in range(i, m) if M[k][j] != 0)
        M[i], M[r] = M[r], M[i]
        pt = M[i][j]
        M[i] = [v / pt for v in M[i]]
        for k in range(m):
            if k != i and M[k][j] != 0:
                h = M[k][j]
                M[k] = [M[k][t] - h * M[i][t] for t in range(len(M[i]))]
    Z = [row[:-1] for row in M]
    xJ = [row[-1] for row in M]
    return Z, xJ


def tim_co_so_don_vi(A):
    """Tìm các cột đơn vị trong A (bài toán dạng chuẩn)."""
    m, n = len(A), len(A[0])
    J = [None] * m
    for j in range(n):
        cot = [Fr(A[i][j]) for i in range(m)]
        if sorted(cot) == [0] * (m - 1) + [1]:
            i = cot.index(1)
            if J[i] is None:
                J[i] = j
    return J


# ---------------------------------------------------------------------------
# THUẬT TOÁN ĐƠN HÌNH
# ---------------------------------------------------------------------------
def don_hinh(c, A, b, J=None, loai="min", in_bang=True, max_lap=50):
    """
    Giải QHTT chính tắc:  f(X) = cᵀx → min (max),  Ax = b,  x ≥ 0.
    c, A, b : dữ liệu bài toán (b ≥ 0)
    J       : danh sách chỉ số cơ sở xuất phát (đánh số từ 1 như giáo trình).
              Nếu None thì tự tìm cơ sở đơn vị (bài toán dạng chuẩn).
    loai    : 'min' hoặc 'max' (max f = −min(−f)).
    Trả về  : (x*, f*, trạng thái)
    """
    n = len(c)
    c_goc = [Fr(v) for v in c]
    c = c_goc[:] if loai == "min" else [-v for v in c_goc]
    ten_f = "f(x)" if loai == "min" else "−f(x)"
    if loai == "max":
        print("Bài toán max: chuyển về  g(X) = −f(X) → min  (bảng đơn hình dùng hệ số −c_j; dòng cuối là −f).")

    # ---- Bước 1: Lập bảng đơn hình đầu tiên ----
    if J is None:
        J = tim_co_so_don_vi(A)
        if None in J:
            print("Ma trận A không chứa đủ m vector đơn vị (bài toán không ở dạng chuẩn).")
            print("⇒ Hãy nhập cơ sở J của một PACB đã biết, hoặc dùng Bài 2 (hai pha) / Bài 3 (hàm phạt).")
            return None, None, "khong_co_co_so"
    else:
        J = [j - 1 for j in J]
    try:
        Z, xJ = dua_ve_co_so_don_vi(A, b, J)
    except (StopIteration, ZeroDivisionError):
        print("Các cột A_j (j ∈ J) không độc lập tuyến tính ⇒ J không phải là cơ sở.")
        return None, None, "loi_co_so"
    if any(v < 0 for v in xJ):
        print("Với cơ sở J đã cho, x_J = B⁻¹b có thành phần âm ⇒ không phải PACB.")
        return None, None, "loi_co_so"

    X0 = [Fr(0)] * n
    for i, j in enumerate(J):
        X0[j] = xJ[i]
    print("PACB xuất phát X⁰ =", "(" + "; ".join(ps(v) for v in X0) + ")")
    print("J(X⁰) =", "{" + "; ".join(str(j + 1) for j in J) + "}")

    k = 1
    while k <= max_lap:
        # Tính f(x) = Σ c_j x_j và ước lượng Δ_s = Σ c_j z_js − c_s
        f = sum(c[J[i]] * xJ[i] for i in range(len(J)))
        delta = [sum(c[J[i]] * Z[i][s] for i in range(len(J))) - c[s] for s in range(n)]

        # ---- Bước 2: Kiểm tra dấu hiệu tối ưu ----
        if all(d <= 0 for d in delta):
            if in_bang:
                in_bang_don_hinh(f"Bảng đơn hình B{k}", c, J, Z, xJ, delta, f, ten_f=ten_f)
            print(f"\nBước 2: Δ_s ≤ 0 với mọi s  ⇒  phương án hiện tại là PATƯ.")
            x = [Fr(0)] * n
            for i, j in enumerate(J):
                x[j] = xJ[i]
            fx = sum(c_goc[j] * x[j] for j in range(n))
            # nghiệm không duy nhất nếu có Δ_j = 0 với j ∉ J
            ngoai = [j for j in range(n) if j not in J and delta[j] == 0]
            print("X* = (" + "; ".join(ps(v) for v in x) + ")")
            print("J* = {" + "; ".join(str(j + 1) for j in J) + "}")
            print(f"f{'min' if loai == 'min' else 'max'} = {ps(fx)}")
            if ngoai:
                print("Chú ý: có Δ_j = 0 với j ∉ J* (j = " + ", ".join(str(j + 1) for j in ngoai)
                      + ") ⇒ PATƯ có thể không duy nhất.")
            return x, fx, "toi_uu"

        # ---- Bước 3: Kiểm tra tính không giải được ----
        for s in range(n):
            if delta[s] > 0 and all(Z[i][s] <= 0 for i in range(len(J))):
                if in_bang:
                    in_bang_don_hinh(f"Bảng đơn hình B{k}", c, J, Z, xJ, delta, f, ten_f=ten_f)
                print(f"\nBước 3: Δ_{s + 1} = {ps(delta[s])} > 0 nhưng z_j{s + 1} ≤ 0 ∀j "
                      f"⇒ bài toán không có PATƯ (f không bị chặn {'dưới' if loai == 'min' else 'trên'}).")
                return None, None, "khong_bi_chan"

        # ---- Bước 4a: Chọn vector đưa vào cơ sở: Δ_s = max{Δ_k > 0} ----
        s = max(range(n), key=lambda t: delta[t])
        # ---- Bước 4b: Chọn vector loại khỏi cơ sở: θ₀ = min x_j / z_js ----
        theta = [xJ[i] / Z[i][s] if Z[i][s] > 0 else None for i in range(len(J))]
        r = min((i for i in range(len(J)) if theta[i] is not None), key=lambda i: theta[i])

        if in_bang:
            in_bang_don_hinh(f"Bảng đơn hình B{k}", c, J, Z, xJ, delta, f,
                             pivot=(r, s), theta=theta, ten_f=ten_f)
            print(f"Bước 4: Δ_s = max Δ_k = Δ_{s + 1} = {ps(delta[s])}  ⇒ đưa x{s + 1} vào cơ sở.")
            print(f"        θ₀ = min x_j/z_j{s + 1} = {ps(theta[r])} tại hàng x{J[r] + 1}"
                  f"  ⇒ loại x{J[r] + 1}, phần tử xoay z_rs = {ps(Z[r][s])}.")

        # ---- Bước 5: Thay x_r bằng x_s trong cơ sở ----
        J[r] = s
        # ---- Bước 6: Biến đổi bảng ----
        pt = Z[r][s]
        Z[r] = [v / pt for v in Z[r]]          # hàng xoay chia phần tử xoay
        xJ[r] = xJ[r] / pt
        for i in range(len(J)):                # công thức hình chữ nhật
            if i != r and Z[i][s] != 0:
                h = Z[i][s]
                Z[i] = [Z[i][t] - h * Z[r][t] for t in range(n)]
                xJ[i] = xJ[i] - h * xJ[r]
        k += 1
    print("Vượt quá số bước lặp cho phép.")
    return None, None, "qua_so_lap"


# ---------------------------------------------------------------------------
# VÍ DỤ MINH HỌA
# ---------------------------------------------------------------------------
def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    print("=" * 78)
    print("VÍ DỤ 1 (VD9 trong slide). Bài toán dạng chuẩn:")
    print("  f(x) = 2x1 + 3x2 − x3 − 1/2x4 → min")
    print("  x1 − x2 + x3 + 1/2x4        = 18")
    print("       x2 − 4x3 + 8x4 + x5    = 8")
    print("     −2x2 + 2x3 − 3x4 + x6    = 20")
    print("  xj ≥ 0 (j = 1..6)")
    print("=" * 78)
    c = [2, 3, -1, Fr(-1, 2), 0, 0]
    A = [[1, -1, 1, Fr(1, 2), 0, 0],
         [0, 1, -4, 8, 1, 0],
         [0, -2, 2, -3, 0, 1]]
    b = [18, 8, 20]
    don_hinh(c, A, b)

    print("\n" + "=" * 78)
    print("VÍ DỤ 2 (Ví dụ 12 trong slide). Biết PACB X⁰ = (3, 5, 0, 22, 0, 0, 0):")
    print("  f(X) = 2x1 + x2 + 4x3 + x4 − x5 → min")
    print("  3x1 − x2 + 2x3 + x4      − x6      = 26")
    print("        4x2 − x3      + 2x5     + x7 = 20")
    print("   x1 + 2x2 − 2x3      + x5          = 13")
    print("  xj ≥ 0, j = 1..7")
    print("=" * 78)
    c = [2, 1, 4, 1, -1, 0, 0]
    A = [[3, -1, 2, 1, 0, -1, 0],
         [0, 4, -1, 0, 2, 0, 1],
         [1, 2, -2, 0, 1, 0, 0]]
    b = [26, 20, 13]
    don_hinh(c, A, b, J=[4, 2, 1])


# ---------------------------------------------------------------------------
# NHẬP DỮ LIỆU TỪ BÀN PHÍM (có hướng dẫn từng bước)
# ---------------------------------------------------------------------------
HUONG_DAN = """\
BÀI TOÁN QHTT:  f(x) = c1x1 + ... + cnxn → min (max)
                ai1x1 + ... + ainxn  (≤ / = / ≥)  bi ,  i = 1..m
                xj ≥ 0 ,  j = 1..n
Chương trình sẽ hỏi lần lượt 6 bước; trước mỗi bước có khung giải thích cách xác định."""


def nhap_va_giai():
    import nhap_lieu as nl
    T = 6
    nl.buoc(1, T, "SỐ BIẾN n", *nl.GT_N_BIEN[:3],
            "Ví dụ: đề có các biến x1, x2, x3, x4  ⇒  n = 4.")
    n = nl.doc_so_nguyen("Số biến n", 6)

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
            "Cách 1 - viết biểu thức:   2x1 + 3x2 - x3 - 1/2x4",
            "Cách 2 - viết dãy n hệ số c1 c2 ... cn theo thứ tự x1..xn (biến vắng mặt ghi 0):",
            "         2 3 -1 -1/2 0 0   (n = 6)",
            "Phân số viết 1/2; số thập phân dùng dấu CHẤM (0.5).")
    mau_c = "2x1 + 3x2 - x3 - 1/2x4" if n == 6 else None
    c = nl.doc_ham_tuyen_tinh("Hàm mục tiêu f(x) =", n, mau_c)
    la_mau = mau_c is not None and c == nl.he_so_tuyen_tinh(mau_c, n)

    nl.buoc(5, T, f"CÁC RÀNG BUỘC (nhập {m} dòng, mỗi dòng một ràng buộc)",
            "Mỗi dòng gồm: vế trái  dấu  vế phải.  Dấu gõ là  <=  (≤),  >=  (≥),  =",
            "Cách 1 - biểu thức:  x1 + 2x2 - x3 + x4 = 2      (hằng số ở vế trái tự chuyển sang vế phải)",
            "Cách 2 - hệ số:      1 2 -1 1 = 2                (đủ n hệ số, biến vắng mặt ghi 0)",
            "KHÔNG nhập các dòng xj ≥ 0. Ràng buộc ≤ / ≥ sẽ được tự thêm biến bù về dạng chính tắc.")
    mau = ["x1 - x2 + x3 + 1/2x4 = 18", "x2 - 4x3 + 8x4 + x5 = 8", "-2x2 + 2x3 - 3x4 + x6 = 20"] if la_mau and m == 3 else []
    rb = nl.doc_he_rang_buoc_tuyen_tinh(n, m, mau)
    print("\nBài toán đã nhập:")
    nl.in_qhtt(c, rb, loai)
    c2, A, b, _ = nl.chuyen_chinh_tac(c, rb, loai=loai)
    for i in range(len(b)):                      # bảo đảm b ≥ 0
        if b[i] < 0:
            A[i] = [-v for v in A[i]]
            b[i] = -b[i]
            print(f"Nhân hai vế ràng buộc {i + 1} với −1 để b_{i + 1} ≥ 0.")

    nl.buoc(6, T, "CƠ SỞ J CỦA PHƯƠNG ÁN CỰC BIÊN (PACB) XUẤT PHÁT",
            "Thuật toán đơn hình cần một PACB xuất phát với m biến cơ sở.",
            "• Nhấn Enter: chương trình tự tìm m cột đơn vị trong A (bài toán dạng chuẩn).",
            "  Luôn tìm được khi mọi ràng buộc là ≤ với vế phải ≥ 0 (cơ sở = các biến bù).",
            "• Nếu đề cho sẵn một PACB X⁰: J = chỉ số các thành phần dương của X⁰ (m số).",
            "  Ví dụ: X⁰ = (3, 5, 0, 22, 0, 0, 0)  ⇒  x1, x2, x4 > 0  ⇒  gõ: 1 2 4",
            "• Nếu không có cả hai: dùng Bài 2 (hai pha) hoặc Bài 3 (hàm phạt).")
    s = nl.hoi("Cơ sở J (Enter = tự tìm)", "")
    J = [int(t) for t in s.replace(",", " ").split()] if s else None
    if J is not None and (len(J) != len(b) or not all(1 <= j <= len(c2) for j in J)):
        print(f"   ⚠ J phải gồm đúng {len(b)} chỉ số trong 1..{len(c2)}; chuyển sang tự tìm.")
        J = None
    print()
    x, f, tt = don_hinh(c2, A, b, J=J, loai=loai)
    if x is not None and len(c2) > n:
        print("Nghiệm của bài toán ban đầu: x* = (" + "; ".join(ps(v) for v in x[:n]) + ")")


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 1. THUẬT TOÁN ĐƠN HÌNH GIẢI QHTT DẠNG CHÍNH TẮC", vi_du_mau, nhap_va_giai, HUONG_DAN)
