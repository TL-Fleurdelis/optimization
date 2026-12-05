"""
BÀI 18. GIẢI THUẬT ĐƠN HÌNH BEALE GIẢI QUY HOẠCH TOÀN PHƯƠNG
(Theo slide "Quy hoạch lồi 3", mục 4.3)

Quy hoạch toàn phương (QHTP) dạng chuẩn tắc:
        F(x) = p₀ + ⟨p, x⟩ + ⟨x, Cx⟩ → Min
        x ∈ M = {x ∈ ℝⁿ | Ax ≤ b, x ≥ 0}
C = (c_ij)_{n×n} đối xứng nửa xác định dương, A = (a_ij)_{m×n}, b ≥ 0.
Thêm biến bù x_{n+i} = b_i − Σ a_ij x_j ≥ 0 ta có cơ sở xuất phát
x_{n+i} = b_i, x_1 = ... = x_n = 0.

Ở bước lặp thứ k, giả sử z₁ᵏ, ..., z_tᵏ là các biến phi cơ sở (biến không âm
trong số x_1, ..., x_{n+m} hoặc biến tự do thêm vào trong quá trình giải).
Bảng đơn hình Beale gồm:
  • Bảng trên (biểu diễn các biến):  x_i = d_i0 + Σ_j d_ij z_j ,  i = 1..n+m
  • Bảng dưới (hệ số hàm mục tiêu):  F = Σ_{h,j=0..t} c_hj z_h z_j  (z₀ = 1),
    tức c₀₀ = giá trị F, c₀ⱼ = ½·(hệ số bậc nhất của z_j), c_jj, c_hj = c_jh.

Bước 1. Kiểm tra điều kiện tối ưu và tìm cột xoay.
   Xét hàng đầu của bảng dưới (trừ c₀₀). Tiêu chuẩn tối ưu:
      c₀ⱼ = 0 nếu z_j là biến tự do,   c₀ⱼ ≥ 0 nếu z_j là biến không âm.
   Nếu không thỏa mãn, chọn cột xoay q: ưu tiên z_j tự do có c₀ⱼ ≠ 0; nếu không
   có thì chọn z_j không âm có c₀ⱼ < 0.
Bước 2. Tìm hàng xoay. Lập tỷ số |c₀q|/c_qq nếu c_qq > 0 và các tỷ số
   d_i0/|d_iq| nếu d_iq·c₀q > 0 (i = 1..n+m). Hàng ứng với tỷ số nhỏ nhất là
   hàng xoay p.
   - Nếu tỷ số đầu nhỏ nhất: hàng xoay là hàng q của bảng dưới, biến z_q được
     thay bằng biến tự do mới u = c_q0 + Σ c_qj z_j.
   - Nếu một tỷ số sau nhỏ nhất: hàng xoay p thuộc bảng trên, z_q được thay
     bằng biến không âm x_p.
   Phần tử xoay (PTX) là d_pq hoặc c_qq.
Bước 3. Biến đổi cột xoay: chia các phần tử của cột q cho PTX.
Bước 4. Biến đổi các cột khác:
   (Cột c mới) = (Cột c cũ) − (Phần tử trên cột c và hàng xoay p)·(Cột q mới).
Bước 5. Biến đổi dòng xoay thứ hai (hàng q của bảng dưới): chia cho PTX.
Bước 6. Biến đổi các dòng khác của bảng dưới, h = 0..t:
   (Hàng h mới) = (Hàng h cũ) − (Phần tử cột h trên hàng xoay ban đầu)·(Hàng q).
   Chuyển sang bước k + 1.

Chương trình viết các phép biến đổi qua một thủ tục "hàm xoay" (ham_xoay) như
mục Thực hành yêu cầu; dùng phân số để bảng giống giáo trình.
"""

from fractions import Fraction as Fr
from fractions import Fraction

import numpy as np


def ps(x):
    x = Fr(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def in_bang_beale(k, ten_x, z, D, C, pivot_txt=""):
    t = len(z)
    w = 10
    tieu_de = f"{'':>6}{'1':>{w}}" + "".join(f"{ten:>{w}}" for ten, _ in z)
    print(f"\nBảng đơn hình Beale ở bước lặp {k}" + (f"   ({pivot_txt})" if pivot_txt else ""))
    print(tieu_de)
    for i, ten in enumerate(ten_x):
        print(f"{ten:>6}" + "".join(f"{ps(D[i][j]):>{w}}" for j in range(t + 1)))
    print("-" * (6 + w * (t + 1)))
    ten_duoi = ["1"] + [ten for ten, _ in z]
    for h in range(t + 1):
        print(f"{ten_duoi[h]:>6}" + "".join(f"{ps(C[h][j]):>{w}}" for j in range(t + 1)))


def ham_xoay(D, C, q, r):
    """Thủ tục xoay (Bước 3 → Bước 6).
    q : chỉ số cột xoay (1..t)
    r : hàng xoay ban đầu (r_0, r_1, ..., r_t) — là hàng d_p của bảng trên hoặc
        hàng c_q của bảng dưới; PTX = r_q.
    """
    t1 = len(C)
    ptx = r[q]
    # Bước 3: cột q mới = cột q cũ / PTX
    for M in (D, C):
        for row in M:
            row[q] = row[q] / ptx
    # Bước 4: cột c mới = cột c cũ − r_c · (cột q mới)
    for M in (D, C):
        for row in M:
            for c in range(t1):
                if c != q:
                    row[c] = row[c] - r[c] * row[q]
    # Bước 5: hàng q của bảng dưới chia cho PTX
    C[q] = [v / ptx for v in C[q]]
    # Bước 6: hàng h mới = hàng h cũ − r_h · (hàng q)
    for h in range(t1):
        if h != q:
            C[h] = [C[h][j] - r[h] * C[q][j] for j in range(t1)]


def don_hinh_beale(p0, p, Cmat, A, b, max_lap=50):
    n, m = len(p), len(A)
    # ---- Bảng xuất phát ----
    ten_x = [f"x{i + 1}" for i in range(n + m)]
    z = [(f"x{j + 1}", "kh_am") for j in range(n)]           # biến phi cơ sở
    D = [[Fr(0)] + [Fr(1 if j == i else 0) for j in range(n)] for i in range(n)]
    D += [[Fr(b[i])] + [Fr(-A[i][j]) for j in range(n)] for i in range(m)]
    C = [[Fr(p0)] + [Fr(pj) / 2 for pj in p]]
    C += [[Fr(p[i]) / 2] + [Fr(Cmat[i][j]) for j in range(n)] for i in range(n)]
    print("Cơ sở xuất phát: " + ", ".join(f"x{n + i + 1} = {ps(b[i])}" for i in range(m))
          + ", " + ", ".join(f"x{j + 1}" for j in range(n)) + " = 0")
    so_tu_do = 0
    for k in range(1, max_lap + 1):
        t = len(z)
        # ---- Bước 1: kiểm tra tối ưu, chọn cột xoay ----
        tu_do = [j for j in range(1, t + 1) if z[j - 1][1] == "tu_do" and C[0][j] != 0]
        kh_am = [j for j in range(1, t + 1) if z[j - 1][1] == "kh_am" and C[0][j] < 0]
        if not tu_do and not kh_am:
            in_bang_beale(k, ten_x, z, D, C)
            print("Bước 1: c₀ⱼ = 0 với z_j tự do và c₀ⱼ ≥ 0 với z_j không âm ⇒ tiêu chuẩn tối ưu thỏa mãn.")
            x = [D[i][0] for i in range(n)]
            print(f"\nKết luận: Phương án tối ưu x* = ({', '.join(ps(v) for v in x)}),  F* = {ps(C[0][0])}")
            return x, C[0][0]
        if tu_do:
            q = max(tu_do, key=lambda j: abs(C[0][j]))
        else:
            q = min(kh_am, key=lambda j: C[0][j])
        c0q = C[0][q]
        # ---- Bước 2: tìm hàng xoay ----
        ti_so = []
        if C[q][q] > 0:
            ti_so.append((abs(c0q) / C[q][q], "duoi", None))
        for i in range(n + m):
            if D[i][q] * c0q > 0:
                ti_so.append((D[i][0] / abs(D[i][q]), "tren", i))
        if not ti_so:
            in_bang_beale(k, ten_x, z, D, C)
            print("Không có tỷ số nào ⇒ hàm mục tiêu không bị chặn dưới trên M.")
            return None, None
        ts, loai, p_row = min(ti_so, key=lambda v: v[0])
        mo_ta = (f"cột xoay q = {z[q - 1][0]} (c₀q = {ps(c0q)}); tỷ số: "
                 + ", ".join((f"|c₀q|/c_qq = {ps(v)}" if l == "duoi" else f"d{ten_x[i][1:]}0/|d{ten_x[i][1:]}q| = {ps(v)}")
                             for v, l, i in ti_so))
        in_bang_beale(k, ten_x, z, D, C, mo_ta)
        if loai == "duoi":
            so_tu_do += 1
            ten_moi = f"u{so_tu_do}"
            r = C[q][:]                         # hàng xoay = hàng q của bảng dưới
            print(f"Bước 2: tỷ số nhỏ nhất ở bảng dưới ⇒ thay {z[q - 1][0]} bằng biến tự do mới "
                  f"{ten_moi}, PTX = c_qq = {ps(r[q])}")
            z[q - 1] = (ten_moi, "tu_do")
        else:
            r = D[p_row][:]                     # hàng xoay = hàng p của bảng trên
            print(f"Bước 2: tỷ số nhỏ nhất tại hàng {ten_x[p_row]} ⇒ thay {z[q - 1][0]} bằng "
                  f"{ten_x[p_row]}, PTX = d_pq = {ps(r[q])}")
            z[q - 1] = (ten_x[p_row], "kh_am")
        # ---- Bước 3 → 6: hàm xoay ----
        ham_xoay(D, C, q, r)
    print("Đạt số bước lặp tối đa.")
    return None, None


def vi_du_mau():
    """Chạy các ví dụ minh họa trong slide."""
    print("=" * 80)
    print("VÍ DỤ 1 (trong slide). Giải bài toán QHTP bằng phương pháp đơn hình Beale:")
    print("   f(x) = 20x1² + 5x2² − 18x1x2 − 20x1 − 50x2 → Min")
    print("   x1 +  x2 ≤ 6")
    print("   x1 + 4x2 ≤ 18")
    print("   x1 ≥ 0, x2 ≥ 0")
    print("=" * 80)
    # F = p₀ + ⟨p, x⟩ + ⟨x, Cx⟩ :  ⟨x, Cx⟩ = 20x1² − 18x1x2 + 5x2²  ⇒  C = [[20, −9], [−9, 5]]
    don_hinh_beale(p0=0, p=[-20, -50], Cmat=[[20, -9], [-9, 5]],
                   A=[[1, 1], [1, 4]], b=[6, 18])

    print("\n" + "=" * 80)
    print("VÍ DỤ 2 (nghiệm nằm trong miền, xuất hiện biến tự do):")
    print("   f(x) = x1² + x2² − 2x1 − 4x2 → Min,   x1 + x2 ≤ 4,  x ≥ 0")
    print("   (Nghiệm đúng x* = (1, 2), f* = −5)")
    print("=" * 80)
    don_hinh_beale(p0=0, p=[-2, -4], Cmat=[[1, 0], [0, 1]], A=[[1, 1]], b=[4])


# ---------------------------------------------------------------------------
# NHẬP DỮ LIỆU TỪ BÀN PHÍM (có hướng dẫn từng bước)
# ---------------------------------------------------------------------------
HUONG_DAN = """\
BÀI TOÁN QHTP:  F(x) = p₀ + ⟨p, x⟩ + ⟨x, Cx⟩ → min,   Σ a_ij x_j ≤ b_i (b_i ≥ 0),   x ≥ 0
Chương trình sẽ hỏi lần lượt 3 bước; trước mỗi bước có khung giải thích cách xác định."""


def nhap_va_giai():
    import sympy as sp
    import nhap_lieu as nl
    T = 3
    F_mau = "20x1^2 + 5x2^2 - 18x1x2 - 20x1 - 50x2"

    def kiem_tra(bt):
        try:
            if sp.Poly(bt, *bien).total_degree() > 2:
                return "F phải là đa thức bậc ≤ 2."
        except sp.PolynomialError:
            return "F phải là đa thức bậc hai (không chứa log, exp, ...)."
        return None
    nl.buoc(1, T, "SỐ BIẾN n", *nl.GT_N_BIEN[:3],
            "Chỉ đếm biến gốc; các biến bù x_{n+1}, ... (cơ sở xuất phát) chương trình tự thêm.",
            "Ví dụ 1 trong slide: n = 2.")
    n = nl.doc_so_nguyen("Số biến n", 2)
    bien = nl.tao_bien(n)
    nl.buoc(2, T, "HÀM MỤC TIÊU F(x) - ĐA THỨC BẬC HAI LỒI",
            "Nhập trực tiếp biểu thức F; chương trình tự tách thành p₀, p, C:",
            "   p₀ = F(0),   p_j = ∂F/∂x_j tại 0,   C = ½∇²F   (C đối xứng, cần nửa xác định dương).",
            "Bảng dưới của bảng Beale: c₀₀ = p₀, c₀ⱼ = p_j/2, c_jj = hệ số của x_j², c_ij = ½·hệ số của x_ix_j.",
            "Ví dụ: f = 20x₁² + 5x₂² − 18x₁x₂ − 20x₁ − 50x₂  ⇒ gõ: " + F_mau)
    F_bt = nl.doc_bieu_thuc("Hàm F(x) =", bien, F_mau if n == 2 else None, kiem_tra=kiem_tra)
    mau = nl.la_mau(F_bt, F_mau, bien)
    nl.buoc(3, T, "CÁC RÀNG BUỘC DẠNG ≤ (vế phải b_i ≥ 0)",
            "Mỗi dòng một ràng buộc  vế trái <= b_i ;  Enter trống để kết thúc. Không nhập x ≥ 0.",
            "Ví dụ:  x1 + x2 ≤ 6  ⇒  x1 + x2 <= 6;     x1 + 4x2 ≤ 18  ⇒  x1 + 4x2 <= 18",
            "Phương pháp cần b_i ≥ 0 để có cơ sở xuất phát x_{n+i} = b_i (biến bù), x_1 = ... = x_n = 0.")
    rb = nl.doc_he_rang_buoc_tuyen_tinh(n, None, ["x1 + x2 <= 6", "x1 + 4x2 <= 18"] if mau else [], cac_dau=("<=",))
    if any(bi < 0 for _, _, bi in rb):
        print("⚠ Phương pháp cần b_i ≥ 0 để có cơ sở xuất phát x_{n+i} = b_i.")
        return
    H = sp.hessian(F_bt, bien)
    zero = {v: 0 for v in bien}
    Cm = [[sp.nsimplify(H[i, j] / 2) for j in range(n)] for i in range(n)]
    p = [sp.nsimplify(sp.diff(F_bt, v).subs(zero)) for v in bien]
    p0 = sp.nsimplify(F_bt.subs(zero))
    print(f"\nTách F(x) = p₀ + ⟨p, x⟩ + ⟨x, Cx⟩:  p₀ = {p0},  p = ({'; '.join(map(str, p))}),  C = {[[str(v) for v in r] for r in Cm]}")
    if min(np.linalg.eigvalsh(np.array(Cm, dtype=float))) < -1e-12:
        print("⚠ C không nửa xác định dương ⇒ F không lồi, kết quả chỉ là điểm dừng (có thể không tối ưu).")
    fr = lambda v: Fraction(int(sp.numer(v)), int(sp.denom(v)))
    print("Bài toán:")
    print(f"   F(x) = {nl.dang_toan(F_bt)} → min")
    for a, _, bi in rb:
        print(f"   {nl.bieu_thuc_tuyen_tinh(a)} ≤ {nl.ps(bi)}")
    print(f"   x_j ≥ 0, j = 1..{n}")
    don_hinh_beale(fr(p0), [fr(v) for v in p], [[fr(v) for v in r] for r in Cm],
                   [a for a, _, _ in rb], [bi for _, _, bi in rb])


if __name__ == "__main__":
    from nhap_lieu import chay
    chay("BÀI 18. GIẢI THUẬT ĐƠN HÌNH BEALE GIẢI QUY HOẠCH TOÀN PHƯƠNG", vi_du_mau, nhap_va_giai, HUONG_DAN)
