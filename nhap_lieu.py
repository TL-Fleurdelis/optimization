"""
MODULE NHẬP LIỆU DÙNG CHUNG CHO CÁC BÀI TẬP LỚN TỐI ƯU HÓA
(Đặt file này cùng thư mục với các file baiXX_*.py)

Quy ước nhập liệu chung
-----------------------
• Số: số nguyên, thập phân (dấu CHẤM: 0.5), phân số (1/2), lũy thừa 10 (1e-6),
  biểu thức (sqrt(2), 2/3).
• Vector: các số cách nhau bởi dấu cách, dấu phẩy hoặc chấm phẩy:  8 9   hoặc  8, 9
• Biến: x1, x2, ..., xn  (hàm một biến dùng x).
• Biểu thức:
    lũy thừa  ^ hoặc **     : x1^2, (x1-5)^2
    nhân      * hoặc viết liền: 4(x1-5)^2, 2x1, 12x1x2 (= 12·x1·x2)
    hàm       log (ln), exp, sqrt, sin, cos, abs ;  hằng số e, pi
  Ví dụ: 4(x1-5)^2 + (x2-6)^2     -log(x1) - log(x2)     exp(x1 + 3x2 - 0.1)
• Ràng buộc tuyến tính: viết dạng biểu thức  x1 + 2x2 - x3 <= 6
  hoặc dạng hệ số          1 2 -1 <= 6
  dấu: <=  (≤),  >=  (≥),  =
• Nhấn Enter (để trống) để dùng giá trị mẫu ghi trong ngoặc vuông [ ].
"""

import re
import sys
from fractions import Fraction

import sympy as sp
from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                        implicit_multiplication, convert_xor)

_BIEN_DOI = standard_transformations + (implicit_multiplication, convert_xor)
_CHI_SO_DUOI = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_CHI_SO_TREN = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


class QuayLai(BaseException):
    """Dữ liệu cần biến đổi lại trước khi nhập ⇒ bỏ bài đang nhập, quay về menu."""
    pass


class Thoat(BaseException):
    """Người dùng gõ q (hoặc hết dữ liệu vào) - không bị các khối except Exception bắt."""
    pass


# ---------------------------------------------------------------------------
# HIỂN THỊ BẰNG KÝ HIỆU TOÁN HỌC
# ---------------------------------------------------------------------------
def dang_toan(bt):
    """Chuyển biểu thức (sympy hoặc chuỗi) sang dạng ký hiệu toán học:
    x1**2 → x₁², 4*x1 → 4x₁, a*b → a·b, - → −"""
    s = str(bt) if not isinstance(bt, str) else bt
    s = re.sub(r"\*\*\((-?\d+)\)", lambda m: m.group(1).translate(_CHI_SO_TREN), s)
    s = re.sub(r"\*\*(\d+)", lambda m: m.group(1).translate(_CHI_SO_TREN), s)
    s = s.replace("**", "^")
    s = re.sub(r"(\d)\*(?=[a-zA-Z(])", r"\1", s)          # 4*x1 → 4x1
    s = s.replace("*", "·")
    s = re.sub(r"(?<![a-zA-Z])x(\d+)", lambda m: "x" + m.group(1).translate(_CHI_SO_DUOI), s)
    s = s.replace(" - ", " − ").replace("(-", "(−")
    if s.startswith("-"):
        s = "−" + s[1:]
    return s


def ps(x):
    """In số: phân số gọn (1/2) hoặc thập phân ngắn."""
    if isinstance(x, Fraction) or (isinstance(x, sp.Rational)):
        x = Fraction(int(sp.numer(x)), int(sp.denom(x))) if isinstance(x, sp.Rational) else x
        return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    x = float(x)
    return f"{round(x, 6) + 0.0:g}"


def bieu_thuc_tuyen_tinh(he_so, ten=None):
    """Σ a_j x_j viết đẹp: x₁ + 2x₂ − x₃"""
    ten = ten or [f"x{j + 1}" for j in range(len(he_so))]
    s = ""
    for a, t in zip(he_so, ten):
        if a == 0:
            continue
        a_abs = -a if a < 0 else a
        hs = "" if a_abs == 1 else ps(a_abs)
        if "/" in hs:
            hs += "·"
        s += (" − " if a < 0 else " + ") + hs + dang_toan(t)
    if not s:
        return "0"
    s = s.strip()
    return s[2:] if s.startswith("+ ") else "−" + s[2:]


def in_tieu_de(tieu_de):
    print("\n" + "=" * 90)
    print(tieu_de)
    print("=" * 90)


def in_qhtt(c, rang_buoc, loai="min", ten_ham="f(x)", dau_bien=None):
    """In bài toán QHTT dạng tường minh:
         f(x) = Σ c_j x_j → min
         Σ a_ij x_j  (≤, =, ≥)  b_i
         x_j ≥ 0"""
    ky = {"<=": "≤", ">=": "≥", "=": "="}
    n = len(c)
    print(f"   {ten_ham} = {bieu_thuc_tuyen_tinh(c)} → {loai}")
    print("   với các ràng buộc:")
    for a, d, b in rang_buoc:
        print(f"      {bieu_thuc_tuyen_tinh(a):>30}  {ky[d]}  {ps(b)}")
    if dau_bien is None:
        print(f"      x_j ≥ 0,  j = 1..{n}")


# ---------------------------------------------------------------------------
# ĐỌC DỮ LIỆU CƠ BẢN
# ---------------------------------------------------------------------------
def chuan_hoa(s):
    """Chuẩn hóa ký tự dán từ Word/PDF."""
    thay = {"−": "-", "–": "-", "×": "*", "·": "*", "²": "^2", "³": "^3",
            "≤": "<=", "≥": ">=", "⩽": "<=", "⩾": ">=", "ln(": "log("}
    for a, b in thay.items():
        s = s.replace(a, b)
    s = re.sub(r"(?<![a-zA-Z])x_(\d+)", r"x\1", s)                    # x_1 → x1
    s = re.sub(r"(?<![\w.])0x(\d)", r"0*x\1", s)              # 0x5 (tránh hiểu là số hex)
    for _ in range(3):                                        # x1x2x3 → x1*x2*x3
        s = re.sub(r"(?<![a-zA-Z_])(x\d+)(?=x\d)", r"\1*", s)
    return s.strip()


def hoi(loi_nhac, mac_dinh=None):
    """Đọc một dòng; trả về mac_dinh nếu để trống. Gõ q để thoát."""
    goi_y = f" [{mac_dinh}]" if mac_dinh not in (None, "") else ""
    try:
        s = input(f"{loi_nhac}{goi_y}: ").strip()
    except EOFError:
        raise Thoat()
    if s.lower() in ("q", "quit", "thoat", "thoát"):
        raise Thoat()
    return str(mac_dinh) if s == "" and mac_dinh is not None else s


def _so(s, kieu):
    s = chuan_hoa(s)
    if kieu == "frac":
        try:
            return Fraction(s)
        except (ValueError, ZeroDivisionError):
            v = sp.nsimplify(parse_expr(s, transformations=_BIEN_DOI), rational=True)
            if not v.is_Rational:
                raise ValueError
            return Fraction(int(v.p), int(v.q))
    v = parse_expr(s, local_dict={"e": sp.E, "pi": sp.pi}, transformations=_BIEN_DOI)
    v = complex(sp.N(v))
    if abs(v.imag) > 1e-12:
        raise ValueError
    return v.real


def doc_so(loi_nhac, mac_dinh=None, kieu="float", dieu_kien=None, bao_loi="giá trị không hợp lệ"):
    while True:
        s = hoi(loi_nhac, mac_dinh)
        try:
            v = _so(s, kieu)
            if dieu_kien and not dieu_kien(v):
                print(f"   ⚠ {bao_loi}. Nhập lại.")
                continue
            return v
        except Exception:
            print("   ⚠ Không đọc được số. Ví dụ hợp lệ: 3   -2.5   1/2   1e-6. Nhập lại.")


def doc_so_nguyen(loi_nhac, mac_dinh=None, nho_nhat=1, lon_nhat=None):
    while True:
        s = hoi(loi_nhac, mac_dinh)
        try:
            v = int(s)
            if v < nho_nhat or (lon_nhat is not None and v > lon_nhat):
                raise ValueError
            return v
        except ValueError:
            gh = f"từ {nho_nhat}" + (f" đến {lon_nhat}" if lon_nhat else "")
            print(f"   ⚠ Cần nhập số nguyên {gh}. Nhập lại.")


def doc_vector(loi_nhac, n, mac_dinh=None, kieu="float"):
    """Đọc vector n thành phần, các số cách nhau bởi dấu cách / phẩy / chấm phẩy."""
    while True:
        s = hoi(loi_nhac, mac_dinh)
        s = s.strip().strip("()[]")
        phan = [p for p in re.split(r"[\s,;]+", s) if p]
        if len(phan) != n:
            print(f"   ⚠ Cần đúng {n} số (đang có {len(phan)}). Ví dụ: "
                  + " ".join(["1"] * n) + ". Nhập lại.")
            continue
        try:
            return [_so(p, kieu) for p in phan]
        except Exception:
            print("   ⚠ Có thành phần không phải số. Nhập lại.")


def hoi_co_khong(loi_nhac, mac_dinh="c"):
    while True:
        s = hoi(loi_nhac + " (c/k)", mac_dinh).lower()
        if s in ("c", "co", "có", "y", "yes"):
            return True
        if s in ("k", "khong", "không", "n", "no"):
            return False
        print("   ⚠ Gõ c (có) hoặc k (không).")


def chon(loi_nhac, lua_chon, mac_dinh="1"):
    """lua_chon: danh sách mô tả; trả về chỉ số 1..len."""
    for i, mo_ta in enumerate(lua_chon, 1):
        print(f"   {i}. {mo_ta}")
    return doc_so_nguyen(loi_nhac, mac_dinh, 1, len(lua_chon))


# ---------------------------------------------------------------------------
# ĐỌC BIỂU THỨC
# ---------------------------------------------------------------------------
def tao_bien(n, mot_bien_la_x=False):
    if n == 1 and mot_bien_la_x:
        return [sp.Symbol("x")]
    return list(sp.symbols(f"x1:{n + 1}"))


def phan_tich(s, bien):
    """Chuỗi → biểu thức sympy, kiểm tra chỉ chứa các biến cho phép."""
    s = chuan_hoa(s)
    tu_dien = {str(v): v for v in bien}
    tu_dien.update({"e": sp.E, "pi": sp.pi, "log": sp.log, "exp": sp.exp,
                    "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "abs": sp.Abs})
    if re.search(r"(<=|>=|=)", s):
        raise ValueError("biểu thức không được chứa dấu =, <=, >=")
    try:
        bt = parse_expr(s, local_dict=tu_dien, transformations=_BIEN_DOI)
    except Exception:
        raise ValueError("sai cú pháp — kiểm tra dấu ngoặc, dấu phép toán")
    la = bt.free_symbols - set(bien)
    if la:
        raise ValueError("ký hiệu không hợp lệ: " + ", ".join(sorted(map(str, la)))
                         + " (chỉ dùng " + ", ".join(map(str, bien))
                         + "; nếu đề có thêm biến thì số biến n đã nhập chưa đúng)")
    return bt


def doc_bieu_thuc(loi_nhac, bien, mac_dinh=None, ten="F(x)", kiem_tra=None, xac_nhan=True):
    """Đọc biểu thức hàm theo các biến 'bien', in lại dạng toán học để xác nhận."""
    while True:
        s = hoi(loi_nhac, mac_dinh)
        try:
            bt = phan_tich(s, bien)
        except Exception as loi:
            ly_do = str(loi) if isinstance(loi, ValueError) else "sai cú pháp — kiểm tra dấu ngoặc, dấu phép toán"
            print(f"   ⚠ Không đọc được biểu thức ({ly_do}).")
            print("     Ví dụ đúng: 4(x1-5)^2 + (x2-6)^2,  2*x1*x2 - log(x1),  x1^2 + 3x1x2")
            continue
        if kiem_tra:
            thong_bao = kiem_tra(bt)
            if thong_bao:
                print(f"   ⚠ {thong_bao}")
                continue
        print(f"   ⇒ {ten} = {dang_toan(bt)}")
        if not xac_nhan or hoi_co_khong("   Biểu thức đúng chưa?", "c"):
            return bt


def tach_tuyen_tinh(bt, bien):
    """Biểu thức tuyến tính → (hệ số, hằng số). Báo lỗi nếu không tuyến tính."""
    bt = sp.expand(bt)
    he_so = []
    for v in bien:
        a = sp.diff(bt, v)
        if a.free_symbols:
            raise ValueError("biểu thức không tuyến tính")
        he_so.append(a)
    hang = bt.subs({v: 0 for v in bien})
    if bt.free_symbols and not all(sp.diff(bt, v).free_symbols == set() for v in bien):
        raise ValueError("biểu thức không tuyến tính")
    return he_so, hang


def _sang_so(v, kieu):
    v = sp.nsimplify(v, rational=True) if kieu == "frac" else v
    if kieu == "frac":
        return Fraction(int(sp.numer(v)), int(sp.denom(v)))
    return float(v)


def he_so_tuyen_tinh(s, n, kieu="frac"):
    """'2x1 + 3x2 - x3' hoặc '2 3 -1' → danh sách n hệ số. Lỗi → ValueError."""
    s = chuan_hoa(s)
    if re.search(r"x\d", s):
        bien = tao_bien(n)
        hs, _ = tach_tuyen_tinh(phan_tich(s, bien), bien)
        return [_sang_so(a, kieu) for a in hs]
    c = [_so(p, kieu) for p in re.split(r"[\s,;]+", s.strip("()[]")) if p]
    if len(c) != n:
        raise ValueError(f"cần đúng {n} hệ số (đang có {len(c)})")
    return c


def doc_ham_tuyen_tinh(loi_nhac, n, mac_dinh=None, kieu="frac"):
    """Đọc hàm mục tiêu tuyến tính: '2x1 + 3x2 - x3' hoặc dãy hệ số '2 3 -1'."""
    while True:
        try:
            c = he_so_tuyen_tinh(hoi(loi_nhac, mac_dinh), n, kieu)
            print(f"   ⇒ f(x) = {bieu_thuc_tuyen_tinh(c)}")
            return c
        except Exception as loi:
            print(f"   ⚠ {loi}. Ví dụ: 2x1 + 3x2 - x3   hoặc   2 3 -1. Nhập lại.")


def phan_tich_rang_buoc(s, n, cac_dau=("<=", "=", ">="), kieu="frac"):
    """Chuỗi 'x1 + 2x2 - x3 <= 6' hoặc '1 2 -1 <= 6' → (a, dấu, b). Lỗi → ValueError."""
    bien = tao_bien(n)
    s = chuan_hoa(s)
    m = re.match(r"^(.*?)(<=|>=|=)(.*)$", s)
    if not m:
        raise ValueError("thiếu dấu <=, >= hoặc =")
    trai, dau, phai = m.group(1).strip(), m.group(2), m.group(3).strip()
    if dau not in cac_dau:
        raise ValueError("bài này chỉ cho phép dấu " + ", ".join(cac_dau))
    if re.search(r"x\d", trai) or re.search(r"x\d", phai):
        bt = phan_tich(trai, bien) - phan_tich(phai, bien)
        hs, hang = tach_tuyen_tinh(bt, bien)
        a = [_sang_so(v, kieu) for v in hs]
        b = _sang_so(-hang, kieu)
    else:
        a = [_so(p, kieu) for p in re.split(r"[\s,;]+", trai.strip("()[]")) if p]
        if len(a) != n:
            raise ValueError(f"vế trái cần đúng {n} hệ số (đang có {len(a)})")
        b = _so(phai, kieu)
    return a, dau, b


def doc_he_rang_buoc_tuyen_tinh(n, m=None, mau=None, cac_dau=("<=", "=", ">="), kieu="frac", ten="Ràng buộc"):
    """Đọc m ràng buộc tuyến tính. Nếu m = None: đọc tới khi gặp dòng trống
    (mỗi dòng có giá trị mẫu thì Enter = dùng mẫu)."""
    mau = mau or []
    ds = []
    i = 0
    vd = "x1 + 2x2 - x3 <= 6   hoặc   1 2 -1 <= 6"
    while m is None or i < m:
        md = mau[i] if i < len(mau) else ("" if m is None else None)
        nhac = f"   {ten} {i + 1}" + (" (Enter trống để kết thúc)" if m is None and md == "" else "")
        s = hoi(nhac, md)
        if s == "" and m is None:
            break
        try:
            a, dau, bi = phan_tich_rang_buoc(s, n, cac_dau, kieu)
            khac_0 = [j for j in range(n) if a[j] != 0]
            if (bi == 0 and len(khac_0) == 1
                    and ((dau == ">=" and a[khac_0[0]] > 0) or (dau == "<=" and a[khac_0[0]] < 0))):
                print(f"   ⓘ x{khac_0[0] + 1} ≥ 0 là điều kiện dấu (đã mặc định) ⇒ bỏ qua, KHÔNG tính vào m.")
                if m is not None:
                    m -= 1
                continue
            if (bi == 0 and len(khac_0) == 1
                    and ((dau == "<=" and a[khac_0[0]] > 0) or (dau == ">=" and a[khac_0[0]] < 0))):
                j = khac_0[0] + 1
                print(f"   ⚠ x{j} ≤ 0 là điều kiện dấu KHÔNG DƯƠNG, không nhập như ràng buộc"
                      f" (vì chương trình mặc định x{j} ≥ 0, nhập vào sẽ ép x{j} = 0).")
                print(f"     Hãy ĐỔI BIẾN x{j} = −x{j}' (x{j}' ≥ 0): đổi dấu mọi hệ số của x{j} trong hàm mục tiêu")
                print(f"     và các ràng buộc, giải xong thì x{j} = −x{j}'.")
                print("     (Biến tự do, không ràng buộc dấu: x = x' − x'' với x', x'' ≥ 0.)")
                raise QuayLai()
            ds.append((a, dau, bi))
            i += 1
        except Exception as loi:
            print(f"   ⚠ {loi}. Ví dụ: {vd}. Nhập lại.")
    return ds


def doc_rang_buoc_phi_tuyen(bien, mau=None, ten="g"):
    """Đọc các ràng buộc g_i(x) ≤ 0 (mỗi dòng một ràng buộc, Enter để kết thúc).
    Cho phép viết  8x1^2 + x2^2 <= 2  (tự chuyển thành 8x1² + x2² − 2 ≤ 0)."""
    mau = mau or []
    ds = []
    i = 0
    while True:
        md = mau[i] if i < len(mau) else ""
        s = chuan_hoa(hoi(f"   {ten}{i + 1}", md))
        if s == "":
            break
        m = re.match(r"^(.*?)(<=|>=)(.*)$", s)
        try:
            if not m:
                raise ValueError("thiếu dấu <= hoặc >=")
            trai, dau, phai = m.groups()
            g = phan_tich(trai, bien) - phan_tich(phai, bien)
            if dau == ">=":
                g = -g
            g = sp.expand(g)
            print(f"      ⇒ {ten}{i + 1}(x) = {dang_toan(g)} ≤ 0")
            ds.append(g)
            i += 1
        except Exception as loi:
            print(f"   ⚠ {loi}. Ví dụ: x1 + x2 - 1 <= 0   hoặc   8x1^2 + x2^2 <= 2   hoặc   x1 >= 0")
    return ds


# ---------------------------------------------------------------------------
# CHUYỂN QHTT VỀ DẠNG CHÍNH TẮC
# ---------------------------------------------------------------------------
def chuyen_chinh_tac(c, rang_buoc, in_ra=True, loai="min"):
    """Thêm biến bù: ≤ thì +x_{n+i}, ≥ thì −x_{n+i}. Trả về (c', A, b, số biến gốc)."""
    n = len(c)
    so_bu = sum(1 for _, d, _ in rang_buoc if d != "=")
    A, b = [], []
    k = n
    ghi_chu = []
    for a, d, bi in rang_buoc:
        hang = list(a) + [Fraction(0)] * so_bu
        if d == "<=":
            hang[k] = Fraction(1)
            ghi_chu.append(f"x{k + 1}")
            k += 1
        elif d == ">=":
            hang[k] = Fraction(-1)
            ghi_chu.append(f"x{k + 1}")
            k += 1
        A.append(hang)
        b.append(bi)
    c2 = list(c) + [Fraction(0)] * so_bu
    if in_ra and so_bu:
        print(f"\nĐưa về dạng chính tắc: thêm các biến bù {', '.join(ghi_chu)} ≥ 0 (hệ số 0 trong hàm mục tiêu):")
        in_qhtt(c2, [(A[i], "=", b[i]) for i in range(len(A))], loai)
    return c2, A, b, n


# ---------------------------------------------------------------------------
# HÀM CHẠY CHUNG: menu chọn ví dụ mẫu / nhập dữ liệu
# ---------------------------------------------------------------------------
HUONG_DAN_CHUNG = """\
HƯỚNG DẪN NHẬP:
  • Nhấn Enter để dùng giá trị mẫu trong [ ];  gõ q để thoát.
  • Số thập phân dùng dấu CHẤM (0.5); được nhập phân số 1/2.
  • Biến: x1, x2, ..., xn.  Lũy thừa: ^  (x1^2).  Nhân: * hoặc viết liền (2x1, 4(x1-5)^2, x1x2).
  • Hàm: log (= ln), exp, sqrt, sin, cos;  hằng số e, pi."""


def chay(ten_bai, vi_du_mau, nhap_va_giai, huong_dan_rieng=""):
    print("#" * 90)
    print(ten_bai)
    print("#" * 90)
    try:
        while True:
            print("\nChọn chế độ:")
            ch = chon("Lựa chọn", ["Chạy các ví dụ mẫu trong slide",
                                   "Nhập dữ liệu bài toán mới", "Thoát"], "2")
            if ch == 3:
                break
            if ch == 1:
                vi_du_mau()
            else:
                print("\n" + HUONG_DAN_CHUNG)
                if huong_dan_rieng:
                    print(huong_dan_rieng)
                try:
                    nhap_va_giai()
                except QuayLai:
                    print("\n⇒ Dừng bài đang nhập. Hãy biến đổi đề như hướng dẫn trên rồi chọn 2 để nhập lại.")
            if not hoi_co_khong("\nTiếp tục giải bài khác?", "k"):
                break
    except (Thoat, KeyboardInterrupt):
        print("\nĐã thoát.")
    sys.exit(0)


def ham_so(bt, bien):
    """Biểu thức sympy → hàm số F(x) (x là vector); trả về +∞ nếu x ngoài miền xác định."""
    import math
    import numpy as np
    f = sp.lambdify([bien], bt, "numpy")

    def F(x):
        with np.errstate(all="ignore"):
            try:
                v = complex(f(np.asarray(x, dtype=float)))
            except (ValueError, ZeroDivisionError, OverflowError, TypeError):
                return math.inf
        return v.real if abs(v.imag) < 1e-12 and math.isfinite(v.real) else math.inf
    return F


def doc_ham_n_bien(n_mac_dinh=2, F_mau=None, x0_mau=None, ten="F(x)"):
    """Đọc n, biểu thức F(x1..xn) và điểm xuất phát x⁰."""
    n = doc_so_nguyen("Số biến n", n_mac_dinh)
    bien = tao_bien(n)
    if n != n_mac_dinh:
        F_mau = x0_mau = None
    F_bt = doc_bieu_thuc(f"Hàm {ten} =", bien, F_mau, ten=ten)
    x0 = doc_vector(f"Điểm xuất phát x⁰ ({n} số)", n, x0_mau)
    return n, bien, F_bt, x0


def la_mau(bt, chuoi_mau, bien):
    """True nếu biểu thức người dùng nhập trùng biểu thức mẫu (khi đó mới gợi ý
    tiếp các ràng buộc mẫu; ngược lại để trống cho người dùng tự nhập)."""
    if chuoi_mau is None:
        return False
    try:
        return sp.simplify(bt - phan_tich(chuoi_mau, bien)) == 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# KHUNG HƯỚNG DẪN TỪNG BƯỚC NHẬP
# ---------------------------------------------------------------------------
def buoc(k, tong, tieu_de, *dong):
    """In khung hướng dẫn trước mỗi ô nhập:
       ┌─ Bước k/tong: tiêu đề
       │  giải thích / cách xác định / ví dụ
       └────────"""
    print(f"\n┌─ BƯỚC {k}/{tong}: {tieu_de}")
    for d in dong:
        for dd in d.split("\n"):
            print(f"│  {dd}")
    print("└" + "─" * 78)


# Các đoạn giải thích dùng lại nhiều lần
GT_N_BIEN = ("n = số biến của bài toán, tức số biến x1, x2, ..., xn xuất hiện trong đề.",
             "Cách xác định: tìm chỉ số lớn nhất của x trong hàm mục tiêu và các ràng buộc.",
             "KHÔNG đếm biến bù / biến giả (chương trình tự thêm).",
             "Ví dụ: F(x) = 4(x1−5)² + (x2−6)²  ⇒  n = 2.")

GT_EPS = ("ε là độ chính xác mong muốn (điều kiện dừng của thuật toán).",
          "Thường chọn 1e-4 ... 1e-8. ε càng nhỏ ⇒ nghiệm càng chính xác nhưng càng nhiều bước lặp.",
          "Cách nhập: 1e-6 (= 10⁻⁶) hoặc 0.000001.")

GT_X0 = ("x⁰ là điểm xuất phát của thuật toán lặp: gồm n số, cách nhau bởi dấu cách.",
         "Cách xác định: lấy theo đề bài (đề thường cho 'xuất phát x⁰ = ...');",
         "nếu đề không cho thì chọn một điểm bất kỳ thuộc miền xác định của F",
         "(ví dụ 0 0, hoặc 1 1 nếu F có log(x_i)). Điểm càng gần nghiệm thì hội tụ càng nhanh.",
         "Ví dụ: đề cho x⁰ = (8; 9)  ⇒  gõ: 8 9")

GT_HAM = ("Viết hàm theo các biến x1, ..., xn như viết tay:",
          "  • lũy thừa: ^   (x1^2 là x₁²)      • nhân: * hoặc viết liền (2x1, 4(x1-5)^2, x1x2)",
          "  • phân số: 1/2x1 (= ½x₁)          • hàm: log (= ln), exp, sqrt, sin, cos; hằng số e, pi",
          "Sau khi nhập, chương trình in lại biểu thức dạng toán học để bạn kiểm tra.")
