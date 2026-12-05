<img width="1890" height="972" alt="image" src="https://github.com/user-attachments/assets/0b21c0c3-be8d-41f6-a1b2-9fd1a5628459" /># Bài tập lớn Tối ưu hóa: chương trình Python

Mỗi chủ đề có yêu cầu viết chương trình nằm trong một file riêng. Mỗi file có hai chế độ: chạy ví dụ mẫu trong slide, hoặc nhập dữ liệu bài toán mới từ bàn phím.
Mỗi file gồm:

- **docstring đầu file**: phát biểu bài toán và các bước thuật toán, ký hiệu theo slide bài giảng;
- **phần cài đặt**: từng bước được chú thích đúng tên trong giáo trình ("Bước khởi tạo", "Bước lặp thứ k", "Bước 1…6");
- **`vi_du_mau()`**: các ví dụ minh họa trong slide;
- **`nhap_va_giai()`**: nhập dữ liệu có hướng dẫn, in lại bài toán bằng ký hiệu toán học rồi giải từng bước.

## Giao diện đồ họa (chạy tất cả bài trên một giao diện)

```bash
pip install numpy sympy streamlit matplotlib
#  Ubuntu báo "externally-managed-environment" thì dùng:
#  pip install --break-system-packages numpy sympy streamlit matplotlib
cd "đường/dẫn/tới/optimization"
streamlit run app.py
```

Trình duyệt sẽ tự mở trang `http://localhost:8501`. Nếu không tự mở, bạn mở tay địa chỉ này. Trên giao diện:

- **Thanh bên trái:** chọn 1 trong 15 bài.
- **Tab "Nhập & giải":** dữ liệu mặc định là ví dụ trong slide, sửa trực tiếp vào các ô.
  - Ràng buộc gõ mỗi dòng một ràng buộc; số biến n và số ràng buộc m được đếm tự động.
  - Bên phải các ô nhập, bài toán được hiển thị lại bằng công thức toán để kiểm tra.
  - Bấm **▶ Giải** để xem kết quả, đồ thị (bài 1–2 biến) và lời giải chi tiết từng bước (bảng đơn hình, các bước lặp). Có nút tải lời giải về dạng .txt.
- **Khung "📚 Ví dụ mẫu":** mỗi bài có 1–6 ví dụ (lấy từ slide và các trường hợp đặc biệt), kèm **đáp số** để đối chiếu. Chọn ví dụ rồi bấm **Nạp ví dụ** thì dữ liệu tự điền vào các ô; bấm **Xóa trắng** để tự nhập đề của mình.
- **Bảng "🔍 Kiểm tra dữ liệu"** (bên phải, cập nhật mỗi khi bạn sửa một ô):
  - ✅ = đúng, kèm công thức mà chương trình đọc được để bạn so với đề;
  - ⚠️ = vẫn giải được nhưng cần chú ý (ví dụ dòng `x1 >= 0` bị bỏ qua);
  - ❌ = sai, kèm lý do và ví dụ cách sửa.
  - Mỗi dòng ràng buộc được kiểm tra riêng. Nút **▶ Giải** chỉ bật khi không còn ❌.
- **Tab "Hướng dẫn nhập":** cách xác định từng dữ liệu cho bài đang chọn.
- **Tab "Thuật toán":** các bước của thuật toán theo giáo trình.
- **Nút "↺ Nạp lại ví dụ mẫu":** đưa các ô nhập về ví dụ trong slide.

Ngoài giao diện, các file `baiXX_*.py` vẫn chạy được trên terminal như trước.

## Chạy trên terminal (từng bài)

```bash
pip install numpy sympy
cd "đường/dẫn/tới/optimization"
python3 bai01_don_hinh.py
```

**File `nhap_lieu.py` phải nằm cùng thư mục** với các file `baiXX_*.py`: đây là module nhập liệu và hiển thị ký hiệu toán học dùng chung.

Khi chạy, mỗi chương trình hiện menu:

```
Chọn chế độ:
   1. Chạy các ví dụ mẫu trong slide
   2. Nhập dữ liệu bài toán mới
   3. Thoát
```

## Cách nhập dữ liệu (chế độ 2)

**Xem file `HUONG_DAN_NHAP.md`**: với mỗi bài có một đề mẫu và bảng chỉ cách đọc đề, xác định từng dữ liệu, rồi gõ gì. Khi chạy, trước mỗi ô nhập chương trình cũng in khung `┌─ BƯỚC k/N` giải thích ô đó là gì, cách xác định từ đề và ví dụ.


- **Enter** (để trống): dùng giá trị mẫu ghi trong `[ ]`. Nhấn Enter liên tục sẽ giải lại ví dụ trong slide. Các ràng buộc mẫu chỉ được gợi ý khi bạn giữ nguyên hàm mẫu.
- **q**: thoát bất cứ lúc nào.
- **Số**: `3`, `-2.5` (dấu **chấm**), `1/2`, `1e-6`, `sqrt(2)`.
- **Vector**: các số cách nhau bởi dấu cách hoặc dấu phẩy, ví dụ `8 9` hoặc `8, 9`.
- **Biến**: `x1, x2, …, xn`. Riêng hàm một biến (Bài 6, 7) dùng `x`.
- **Biểu thức**:

| Viết | Nghĩa |
|---|---|
| `x1^2` hoặc `x1**2` | x₁² |
| `2x1`, `4(x1-5)^2`, `x1x2`, `12x1x2` | 2x₁, 4(x₁−5)², x₁x₂, 12x₁x₂ (nhân có thể viết liền) |
| `log(x1)` hoặc `ln(x1)` | logarit tự nhiên |
| `exp(x1)`, `e^x1`, `sqrt(x1)`, `sin`, `cos`, `pi` | hàm và hằng số thông dụng |
| `1/2x4` | ½·x₄ |

- **Ràng buộc tuyến tính**: mỗi dòng một ràng buộc, viết dạng biểu thức `x1 + 2x2 - x3 <= 6` hoặc dạng hệ số `1 2 -1 <= 6`. Các dấu được dùng: `<=`, `>=`, `=` (có thể dán ký tự ≤, ≥).
- **Ràng buộc phi tuyến** (Bài 15, 17): ví dụ `8x1^2 + x2^2 <= 2`, `x1 >= 0`. Chương trình tự chuyển về dạng gᵢ(x) ≤ 0.
- Sau mỗi biểu thức, chương trình **in lại bằng ký hiệu toán học** (ví dụ `4(x₁ − 5)² + (x₂ − 6)²`) và hỏi lại xem đúng chưa. Nếu nhập sai cú pháp hoặc dùng biến lạ, chương trình báo lỗi và cho nhập lại.

### Dữ liệu cần nhập cho từng bài

| Bài | Dữ liệu nhập | Ví dụ |
|---|---|---|
| 1, 2, 3 (QHTT) | n, m, min/max, hàm mục tiêu, m ràng buộc; Bài 1 thêm cơ sở J (có thể bỏ trống) | `3x1 + 5x2` ; `x1 <= 4` ; `3x1 + 2x2 >= 18` |
| 6, 7 | F(x), a, b, ε | `x^4 - 14x^3 + 60x^2 - 70x`, 0, 2, 1e-4 |
| 8 | n, F, x⁰, ε | `4(x1-5)^2 + (x2-6)^2`, `8 9` |
| 9 | n, F, x⁰, δ, ε | `(x1-5)^2 + (x2-6)^2`, `8 9`, 0.5 |
| 10 | n, F, x⁰, ε, chọn thuật toán; Armijo: λ, θ; quán tính: L, μ (gợi ý sẵn từ Hessian) | `2x1^2 + x2^2 + x1x2 - x1 - x2` |
| 11 | n, F, x⁰, ε | `100(x2 - x1^2)^2 + (1 - x1)^2`, `-1.2 1` |
| 12 | n, f, x¹, ε (H₁ = I) | `1/2(x1^2 + 5x2^2 + 25x3^2) + x1 + x2 + x3` |
| 14 | n, F lồi, các ràng buộc tuyến tính, x¹ (bỏ trống thì dùng đơn hình hai pha) | `x1 + x2 <= 1` ; `x1 <= 1/2` |
| 15 | n, F, các gᵢ phi tuyến, đa diện Q, x⁰ (thỏa Slater) | `8x1^2 + x2^2 <= 2` |
| 16 | n, f, các ràng buộc Ax = b, x⁰ cho (a) và/hoặc (b) | `-log(x1) - log(x2) - log(x3) - log(x4)` ; `x1 + x2 + x3 + x4 = 1` |
| 17 | n, f, các gᵢ ≤ 0, Ax = b (có thể không có), x⁰ (bỏ trống thì tự tìm), τ, l, ε | `x1 >= 0` ; `x1 + x2 + x3 = 1` |
| 18 | n, F bậc hai, các ràng buộc ≤ (b ≥ 0) | `20x1^2 + 5x2^2 - 18x1x2 - 20x1 - 50x2` |

Các bài QHTT (1, 2, 3) và Beale (18) dùng phân số (`fractions`), nên bảng đơn hình in ra giống hệt giáo trình (1/2, 3/2, …).

## Danh sách file

| Chủ đề | File | Ví dụ minh họa | Kết quả, so với slide |
|---|---|---|---|
| 1. Đơn hình | `bai01_don_hinh.py` | VD9, Ví dụ 12 | Ví dụ 12: X* = (3,0,0,17,10,0,0), fmin = 13, khớp slide |
| 2. Đơn hình hai pha | `bai02_don_hinh_hai_pha.py` | Ví dụ 15 + một ví dụ vô nghiệm | X* = (3,2,5,0), fmin = 8, khớp slide |
| 3. Hàm phạt (M) | `bai03_ham_phat.py` | Thí dụ 2.4, Ví dụ 15 | x* = (14,0,17,5), F* = 4, khớp từng bảng trong slide |
| 6. Chia đôi | `bai06_chia_doi.py` | F = x³ − 2x² trên [−1;1] | x* = −1 |
| 7. Lát cắt vàng | `bai07_lat_cat_vang.py` | như trên + F = x⁴ − 14x³ + 60x² − 70x | x* ≈ 0.7809 |
| 8. Gauss–Seidel | `bai08_gauss_seidel.py` | 4(x1−5)² + (x2−6)², x⁰ = (8,9) | x* = (5,6), khớp slide |
| 9. Tìm kiếm trực tiếp | `bai09_tim_kiem_truc_tiep.py` | (x1−5)² + (x2−6)², δ = 0.5 | λ = 5, x* = (5,6), khớp slide |
| 10. Gradient, Gradient quán tính | `bai10_gradient.py` | Gradient: argmin và Armijo; quán tính: 2x1² + x2² + x1x2 − x1 − x2 | x* = (1/7, 3/7) |
| 11. Newton | `bai11_newton.py` | Ví dụ slide + hàm Rosenbrock (minh họa hội tụ cấp 2) | x* = (1,1) |
| 12. Tựa Newton (DFP) | `bai12_tua_newton.py` | A = diag(1,5,25), b = (−1,−1,−1) | hội tụ sau 3 bước |
| 14. Frank–Wolfe | `bai14_frank_wolfe.py` | Ví dụ 4.1, Ví dụ 4.2 | 4.1: F* = −70, khớp slide |
| 15. Rosen–Murtagh–Sargent (*làm thêm*) | `bai15_rosen_murtagh_sargent.py` | Ví dụ 4.3 | F* = −70, khớp slide |
| 16. Newton, ràng buộc tuyến tính | `bai16_newton_rang_buoc_tuyen_tinh.py` | Đường trung tâm −Σlog xᵢ, eᵀx = 1 | (a) xuất phát chấp nhận được, (b) xuất phát bất kỳ |
| 17. Hàm chắn Newton | `bai17_ham_chan_newton.py` | Ví dụ 4.3; ví dụ có Ax = b, tự tìm điểm chấp nhận được chặt | đã đối chiếu với scipy |
| 18. Đơn hình Beale | `bai18_don_hinh_beale.py` | Ví dụ 1 trong slide | x* = (2,4), F* = −224, khớp từng bảng |

Chủ đề 4, 5, 13 chỉ yêu cầu trình bày lý thuyết (điều kiện chính quy, KKT, đối ngẫu), nên không có chương trình.
Chủ đề 15 đề chỉ yêu cầu trình bày; file `bai15` được làm thêm theo mục "Thực hành" của slide.

## Một số điểm khác hoặc bổ sung so với slide

- **Bài 6 (chia đôi):** khi x* trùng đúng điểm chia x1 hoặc x2, nếu thu đoạn về [x1; x2] thì có thể làm mất cực tiểu. Vì vậy chương trình chỉ dùng trường hợp a) khi x* nằm hẳn bên trong (x1; x2); ngược lại dùng b) hoặc c).
- **Bài 10 (Armijo):** điều kiện dùng là F(x̄) ≤ F(xᵏ) − θ·λ·‖∇F(xᵏ)‖², với θ ∈ (0,1).
- **Bài 16 (Thuật toán 4.2.2):** dãy α_m = αᵐ được bắt đầu từ m = 0 (bước đầy đủ t = 1), để giữ tốc độ hội tụ cấp hai của Newton.
- **Bài 17:** hệ (4.2.6) được giải trực tiếp dưới dạng ma trận KKT. Kết quả trùng với công thức (4.2.7), nhưng vẫn chạy được khi ∇²F_τ suy biến (xảy ra ở bài toán tăng cường tìm điểm chấp nhận được chặt).
- **Tìm kiếm theo tia argmin:** bài 8, 9, 10, 12 dùng lát cắt vàng (Bài 7). Bài 16, 17 dùng chia đôi trên φ'(t), vì cách này chính xác hơn khi hàm có log.
- **Lỗi đánh máy trong slide Beale, bước lặp 2:** tỷ số đúng là 798/397, slide ghi 798/387.
