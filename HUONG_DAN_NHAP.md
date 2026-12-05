# HƯỚNG DẪN NHẬP DỮ LIỆU CHO TỪNG BÀI

Mỗi bài dưới đây có một **đề mẫu** và bảng chỉ cách **đọc đề → xác định từng dữ liệu → gõ vào chương trình**.
Khi chạy chương trình, trước mỗi ô nhập cũng có khung `┌─ BƯỚC k/N` nhắc lại các hướng dẫn này.

---

## 0. Quy tắc chung (áp dụng cho mọi bài)

**Chạy chương trình:** mở terminal trong thư mục `optimization`, gõ `python3 baiXX_....py`, rồi chọn `2` (Nhập dữ liệu bài toán mới).

| Việc cần làm | Cách gõ |
|---|---|
| Dùng giá trị mẫu trong `[ ]` | nhấn **Enter** |
| Thoát | gõ `q` |
| Số | `3`   `-2.5` (dấu **chấm**)   `1/2`   `1e-6` (= 10⁻⁶)   `sqrt(2)` |
| Vector (điểm x⁰) | các số cách nhau bởi dấu cách: `8 9` (cũng được `8, 9` hoặc `(8; 9)`) |
| Biến | `x1, x2, …, xn`; riêng Bài 6, 7 (một biến) dùng `x` |
| Lũy thừa | `x1^2` (= x₁²), `(x1-5)^2` |
| Phép nhân | `*` hoặc viết liền: `2x1`, `4(x1-5)^2`, `x1x2`, `12x1x2` |
| Phân số trước biến | `1/2x4` (= ½x₄) |
| Hàm | `log(x1)` hoặc `ln(x1)` (logarit tự nhiên), `exp(x1)`, `e^x1`, `sqrt(x1)`, `sin`, `cos` |
| Tổng Σ | phải viết khai triển: −Σᵢ₌₁⁴ log xᵢ → `-log(x1) - log(x2) - log(x3) - log(x4)` |
| Dấu ràng buộc | `<=` (≤), `>=` (≥), `=` |

**Cách xác định các đại lượng hay gặp:**

- **n (số biến):** là chỉ số lớn nhất của x xuất hiện trong đề. Không đếm biến bù và biến giả, vì chương trình tự thêm.
- **m (số ràng buộc, Bài 1–3):** là số dòng ràng buộc có dấu ≤, =, ≥. **Không đếm** dòng xⱼ ≥ 0. Dòng chỉ có một biến như `x1 ≤ 4` vẫn được đếm.
- **x⁰ (điểm xuất phát):** lấy theo đề. Nếu đề không cho, chọn một điểm thuộc miền xác định của hàm, ví dụ `0 0`; nếu hàm có log(xᵢ) thì chọn `1 1`.
- **ε (sai số):** thường từ `1e-4` đến `1e-8`. ε càng nhỏ thì càng chính xác nhưng càng nhiều bước lặp.
- **Ràng buộc:** mỗi dòng có thể viết dạng biểu thức `x1 + 2x2 - x3 <= 6` hoặc dạng hệ số `1 2 -1 <= 6` (đủ n hệ số, biến vắng mặt ghi `0`).

**Kiểm tra:** sau khi bạn nhập một biểu thức, chương trình in lại bằng ký hiệu toán học (ví dụ `F(x) = 4(x₁ − 5)² + (x₂ − 6)²`) và hỏi `Biểu thức đúng chưa? (c/k)`. Nếu nhập sai, chương trình báo lỗi cụ thể và cho nhập lại.

---

## Bài 1. Đơn hình (`bai01_don_hinh.py`)

**Đề mẫu:** f(x) = 3x₁ + 5x₂ → max;  x₁ ≤ 4;  2x₂ ≤ 12;  3x₁ + 2x₂ ≤ 18;  x₁, x₂ ≥ 0.

| Bước | Chương trình hỏi | Cách xác định từ đề | Gõ |
|---|---|---|---|
| 1 | Số biến n | có x₁, x₂ | `2` |
| 2 | Số ràng buộc m | 3 dòng có dấu ≤ (không đếm x ≥ 0) | `3` |
| 3 | Loại bài toán | đề ghi → max | `2` |
| 4 | Hàm mục tiêu | 3x₁ + 5x₂ | `3x1 + 5x2` (hoặc `3 5`) |
| 5 | Ràng buộc 1, 2, 3 | chép từng dòng | `x1 <= 4`; `2x2 <= 12`; `3x1 + 2x2 <= 18` |
| 6 | Cơ sở J | mọi ràng buộc là ≤, vế phải ≥ 0, nên cơ sở là các biến bù | nhấn Enter |

Kết quả: x* = (2; 6), fmax = 36.

**Khi nào phải nhập J:** khi có ràng buộc `=` hoặc `>=`. Nếu đề cho sẵn PACB X⁰, thì J là chỉ số các thành phần dương của X⁰. Ví dụ 12 trong slide: X⁰ = (3, 5, 0, 22, 0, 0, 0) có x₁, x₂, x₄ > 0, nên gõ `1 2 4`. Nếu không biết PACB, dùng Bài 2 hoặc Bài 3.

---

## Bài 2. Đơn hình hai pha (`bai02_don_hinh_hai_pha.py`) và Bài 3. Hàm phạt M (`bai03_ham_phat.py`)

**Đề mẫu (Ví dụ 15):** f = −3x₁ + x₂ + 3x₃ − x₄ → min;
x₁ + 2x₂ − x₃ + x₄ = 2;  2x₁ − 6x₂ + 3x₃ + 3x₄ = 9;  x₁ − x₂ + x₃ − x₄ = 6;  xⱼ ≥ 0.

| Bước | Chương trình hỏi | Cách xác định | Gõ |
|---|---|---|---|
| 1 | n | x₁…x₄ | `4` |
| 2 | m | 3 phương trình | `3` |
| 3 | Loại | min | `1` |
| 4 | Hàm mục tiêu | | `-3x1 + x2 + 3x3 - x4` |
| 5 | Ràng buộc 1–3 | chép từng dòng | `x1 + 2x2 - x3 + x4 = 2` … |

Bài 2 và Bài 3 **không cần** PACB xuất phát, vì chương trình tự thêm biến giả: Bài 2 dùng bài toán phụ P = Σuᵢ, Bài 3 dùng bài toán M.
Có thể nhập ràng buộc `>=`. Ví dụ bài khẩu phần ăn: `3x1 + 2x2 + x3 + 2x4 >= 28`.

Kết quả Ví dụ 15: X* = (3; 2; 5; 0), fmin = 8.

---

## Bài 6. Chia đôi (`bai06_chia_doi.py`) và Bài 7. Lát cắt vàng (`bai07_lat_cat_vang.py`)

**Đề mẫu:** tìm cực tiểu F(x) = x³ − 2x² trên [−1; 1], sai số 10⁻³.

| Bước | Chương trình hỏi | Cách xác định | Gõ |
|---|---|---|---|
| 1 | Hàm F(x) | hàm một biến, biến là `x` | `x^3 - 2x^2` |
| 2 | a | đầu trái của đoạn | `-1` |
| 3 | b | đầu phải (phải có b > a) | `1` |
| 4 | ε | độ dài khoảng cuối cùng | `1e-3` |

Nếu đề không cho đoạn, chọn [a; b] chứa điểm cực tiểu và trên đó F chỉ có một cực tiểu. Có thể xét dấu F'(x) để chọn.

---

## Bài 8. Gauss–Seidel (`bai08_gauss_seidel.py`)

**Đề mẫu:** Min F(x) = 4(x₁ − 5)² + (x₂ − 6)², x⁰ = (8; 9).

| Bước | Chương trình hỏi | Gõ |
|---|---|---|
| 1 | n | `2` |
| 2 | F(x) | `4(x1-5)^2 + (x2-6)^2` |
| 3 | x⁰ | `8 9` |
| 4 | ε (dừng khi ‖xᵏ − xᵏ⁻¹‖ < ε) | `1e-6` |

---

## Bài 9. Tìm kiếm trực tiếp Hooke–Jeeves (`bai09_tim_kiem_truc_tiep.py`)

**Đề mẫu:** Min F(x) = (x₁ − 5)² + (x₂ − 6)², x⁰ = (8; 9), δ = 0.5.

| Bước | Chương trình hỏi | Cách xác định | Gõ |
|---|---|---|---|
| 1 | n | | `2` |
| 2 | F(x) | | `(x1-5)^2 + (x2-6)^2` |
| 3 | x⁰ | | `8 9` |
| 4 | δ | bước thử ±δ theo từng trục; lấy theo đề (slide dùng 0.5) | `0.5` |
| 5 | ε | dừng khi thất bại và δ ≤ ε (ε nhỏ hơn δ) | `1e-3` |

---

## Bài 10. Gradient và Gradient quán tính (`bai10_gradient.py`)

**Đề mẫu:** Min f = 2x₁² + x₂² + x₁x₂ − x₁ − x₂, x⁰ = (1; 1).

| Bước | Chương trình hỏi | Cách xác định | Gõ |
|---|---|---|---|
| 1–3 | n, F, x⁰ | | `2`, `2x1^2 + x2^2 + x1x2 - x1 - x2`, `1 1` |
| 4 | ε (dừng khi ‖∇F‖ < ε) | | `1e-6` |
| 5 | Thuật toán | đề hỏi "Gradient" thì chọn 1 hoặc 2; "Gradient quán tính" thì chọn 3 hoặc 4; muốn so sánh cả bốn thì chọn 5 | `5` |
| 6 | Tham số | Armijo: λ = 1, θ = 0.5. Quán tính: L = λ_max(H), μ = λ_min(H), với H là ma trận Hessian. Chương trình tính sẵn hai giá trị này, nhấn Enter để dùng | Enter |

Cách tự tính L, μ khi F là hàm bậc hai: H = ∇²F = [[4, 1], [1, 2]]. Giá trị riêng của H là 3 ± √2, nên L = 4.414, μ = 1.586.

---

## Bài 11. Newton (`bai11_newton.py`)

**Đề mẫu:** Min F = 100(x₂ − x₁²)² + (1 − x₁)², x⁰ = (−1.2; 1).

| Bước | Chương trình hỏi | Gõ |
|---|---|---|
| 1 | n | `2` |
| 2 | F(x) | `100(x2 - x1^2)^2 + (1 - x1)^2` |
| 3 | x⁰ | `-1.2 1` |
| 4 | ε | `1e-8` |

Chương trình tự tính ∇F và ma trận Hessian H(x) rồi in ra.

---

## Bài 12. Tựa Newton DFP (`bai12_tua_newton.py`)

**Đề mẫu:** min f = ½xᵀAx − bᵀx, A = diag(1, 5, 25), b = (−1; −1; −1).

Bước khai triển trước khi nhập: ½xᵀAx = ½(x₁² + 5x₂² + 25x₃²) và −bᵀx = x₁ + x₂ + x₃.

| Bước | Chương trình hỏi | Gõ |
|---|---|---|
| 1 | n | `3` |
| 2 | f(x) | `1/2(x1^2 + 5x2^2 + 25x3^2) + x1 + x2 + x3` |
| 3 | x¹ | `0 0 0` |
| 4 | ε | `1e-6` |
| 5 | In ma trận Hₖ? | `c` (có) |

Nếu A không phải ma trận chéo, ví dụ A = [[2, 1], [1, 3]], thì ½xᵀAx = x₁² + x₁x₂ + 1.5x₂², nhập là `x1^2 + x1x2 + 1.5x2^2`.

---

## Bài 14. Frank–Wolfe (`bai14_frank_wolfe.py`)

**Đề mẫu (Ví dụ 4.1):** F = 8x₁² + 10x₂² + 12x₁x₂ + 50x₁ − 80x₂ → min;  g₁ = x₁ + x₂ − 1 ≤ 0;  g₂ = x₁ − ½ ≤ 0;  x ≥ 0.

| Bước | Chương trình hỏi | Cách xác định | Gõ |
|---|---|---|---|
| 1 | n | | `2` |
| 2 | F(x) | | `8x1^2 + 10x2^2 + 12x1x2 + 50x1 - 80x2` |
| 3 | Ràng buộc tuyến tính | chuyển gᵢ ≤ 0 thành dạng `… <= hằng số`; không nhập x ≥ 0 | `x1 + x2 <= 1`; `x1 <= 1/2`; Enter trống |
| 4 | x¹ ∈ C | x¹ phải thỏa mọi ràng buộc và x¹ ≥ 0; (0; 0) thỏa | `0 0` (Enter trống thì dùng đơn hình hai pha) |

Kết quả: x* = (0; 1), F* = −70.

---

## Bài 15. Rosen–Murtagh–Sargent (`bai15_rosen_murtagh_sargent.py`)

**Đề mẫu (Ví dụ 4.3):** F như Ví dụ 4.1;  g₁ = x₁ + x₂ − 1 ≤ 0;  g₂ = 8x₁² + x₂² − 2 ≤ 0;  x ≥ 0.

| Bước | Chương trình hỏi | Cách xác định | Gõ |
|---|---|---|---|
| 1, 2 | n, F | | `2`, `8x1^2 + 10x2^2 + 12x1x2 + 50x1 - 80x2` |
| 3 | Ràng buộc **phi tuyến** | chỉ nhập các gᵢ có bình phương, log, … | `8x1^2 + x2^2 <= 2`; Enter trống |
| 4 | Đa diện Q ⊃ C | (1) các ràng buộc tuyến tính của C; (2) cận suy từ gᵢ: 8x₁² ≤ 2, suy ra x₁ ≤ ½ | `x1 + x2 <= 1`; `x1 <= 1/2`; Enter trống |
| 5 | x⁰ (điểm Slater) | cần gᵢ(x⁰) < 0: g₂(0, 0) = −2 < 0 | `0 0` |

---

## Bài 16. Newton với ràng buộc Ax = b (`bai16_newton_rang_buoc_tuyen_tinh.py`)

**Đề mẫu (đường trung tâm):** minimize f = −Σᵢ₌₁⁴ log xᵢ, với điều kiện x₁ + x₂ + x₃ + x₄ = 1.

| Bước | Chương trình hỏi | Cách xác định | Gõ |
|---|---|---|---|
| 1 | n | | `4` |
| 2 | f(x) | khai triển Σ | `-log(x1) - log(x2) - log(x3) - log(x4)` |
| 3 | Ax = b | mỗi phương trình một dòng | `x1 + x2 + x3 + x4 = 1`; Enter trống |
| 4 | Thuật toán | (a) x⁰ chấp nhận được, (b) x⁰ bất kỳ; đề hỏi cả hai thì chọn 3 | `3` |
| 5a | x⁰ cho (a) | phải có Ax⁰ = b: 0.1 + 0.2 + 0.3 + 0.4 = 1 | `0.1 0.2 0.3 0.4` |
| 5b | x⁰ cho (b) | chỉ cần thuộc miền xác định (log nên mọi xᵢ > 0) | `1 2 3 4` |

---

## Bài 17. Hàm chắn Newton (`bai17_ham_chan_newton.py`)

**Đề mẫu:** minimize (x₁−1)² + (x₂−2)² + (x₃−3)², với điều kiện x₁ + x₂ + x₃ = 1, x₁ − x₂ = 0.9, x ≥ 0.

| Bước | Chương trình hỏi | Cách xác định | Gõ |
|---|---|---|---|
| 1, 2 | n, f | | `3`, `(x1-1)^2 + (x2-2)^2 + (x3-3)^2` |
| 3 | gᵢ(x) ≤ 0 | **phải tự nhập x ≥ 0** nếu đề có | `x1 >= 0`; `x2 >= 0`; `x3 >= 0`; Enter trống |
| 4 | Ax = b | không có thì nhấn Enter ngay | `x1 + x2 + x3 = 1`; `x1 - x2 = 0.9`; Enter trống |
| 5 | x⁰ chấp nhận được chặt | cần gᵢ(x⁰) < 0 thực sự và Ax⁰ = b; khó tìm tay thì để chương trình tự tìm | Enter |
| 6 | τ, l, ε | τ = 1, l = 10, dừng khi m/τ < ε | Enter, Enter, Enter |

Kết quả: x* ≈ (0.9; 0; 0.1), f* ≈ 12.42.

---

## Bài 18. Đơn hình Beale (`bai18_don_hinh_beale.py`)

**Đề mẫu:** f = 20x₁² + 5x₂² − 18x₁x₂ − 20x₁ − 50x₂ → min;  x₁ + x₂ ≤ 6;  x₁ + 4x₂ ≤ 18;  x ≥ 0.

| Bước | Chương trình hỏi | Cách xác định | Gõ |
|---|---|---|---|
| 1 | n | chỉ đếm biến gốc | `2` |
| 2 | F(x) | đa thức bậc hai; chương trình tự tách p₀, p, C | `20x1^2 + 5x2^2 - 18x1x2 - 20x1 - 50x2` |
| 3 | Ràng buộc ≤ | vế phải phải ≥ 0 | `x1 + x2 <= 6`; `x1 + 4x2 <= 18`; Enter trống |

Bảng dưới của phương pháp Beale được lập như sau:

- c₀₀ = p₀ = 0;
- c₀₁ = −20/2 = −10, c₀₂ = −50/2 = −25 (lấy nửa hệ số bậc nhất);
- c₁₁ = 20, c₂₂ = 5 (hệ số của bình phương);
- c₁₂ = −18/2 = −9 (lấy nửa hệ số của x₁x₂).

Kết quả: x* = (2; 4), F* = −224.
