# Kế hoạch dựng lại UI

Kế hoạch này chia việc dựng lại UI thành ba giai đoạn. Mỗi giai đoạn dùng một nhóm skill, đã cài sẵn trong
`.claude/skills/` (nguồn và license ghi ở [.claude/skills/SOURCES.md](../.claude/skills/SOURCES.md)).

| Giai đoạn | Skill | Kết quả cần có |
| --- | --- | --- |
| 1. Dựng khung và giao diện | `apple-design`, `adapt` | Bố cục mới, phân cấp rõ, chạy đúng ở mọi độ rộng drawer |
| 2. Tương tác | `emil-design-eng`, `interaction-design` | Đủ trạng thái loading / empty / error / success, chuyển động có mục đích |
| 3. Rà soát | `better-interface`, `better-accessibility` (cùng 6 skill `better-*` còn lại) | Một báo cáo xếp hạng, sửa hết lỗi HIGH và MEDIUM |

## Phạm vi

Có hai bề mặt UI, và mức độ được phép thay đổi trên mỗi cái khác nhau:

1. **Dashboard Auto Label** (`app/ui/index.html`, `styles.css`, `app.js`). Mã nguồn thuộc về dự án, nên được dựng
   lại toàn bộ qua cả ba giai đoạn. Nó chạy trong drawer của CVAT (iframe rộng `min(92vw, 1180px)`) và trong
   tab riêng ở `/autolabel/`.
2. **Theme CVAT** (`cvat-ui-integration/src/liquid-glass/`). DOM là của CVAT, dự án chỉ phủ SCSS, token antd và
   nút đổi theme lên trên. Bề mặt này chỉ đi qua giai đoạn 3 (rà soát rồi sửa), không dựng lại bố cục.

Làm dashboard trước, xong cả ba giai đoạn mới chuyển sang rà soát theme CVAT.

## Ràng buộc giữ nguyên

- **API và hành vi không đổi.** `app.js` tìm phần tử theo `id` (`startJobBtn`, `uploadBtn`, `qcIssueList`, ...).
  Giữ nguyên các `id` đó, hoặc sửa `app.js` trong cùng thay đổi. Backend không đổi gì.
- **Token và hướng thẩm mỹ unslop đã chốt:** nền mực trung tính, đường kẻ 8% / 14%, một màu accent phẳng cho
  mỗi tone, nút chính màu mực, bo góc 6 / 8 / 12 / 14, easing `cubic-bezier(0.22, 1, 0.36, 1)` trong 150 ms.
  Không glow, gradient, blur, hay chuyển động lặp.
- **Theme đồng bộ với CVAT:** `data-lg-mode` và `data-lg-tone` trên `<html>`, cùng các khoá localStorage
  `cvat.liquidGlass*`. Đổi theme trong CVAT thì iframe đổi theo.
- **Guideline gán nhãn:** dashboard không bao giờ tự đặt `occluded`.

### Chỗ `apple-design` mâu thuẫn với unslop

`apple-design` khuyên dùng spring, vật liệu trong mờ và blur. Mặc định của kế hoạch là lấy phần **hành vi** của
skill này: phản hồi tức thì, ngắt được giữa chừng, nhất quán không gian, phân cấp bằng bề mặt, typography. Phần
**vật liệu** thì không lấy. Không thêm thư viện spring; dashboard không có thao tác kéo thả trực tiếp, nên
transition CSS là đủ. Nếu muốn có hiệu ứng kính mờ, đó là quyết định đổi hướng thẩm mỹ, cần chốt riêng.

## Hiện trạng (ghi nhận ngày 2026-12-03)

- Dashboard có 2 bước chính (Run, Upload) và 2 phần gấp lại (Auto QC, Review timing). Các phần này xếp một cột,
  có một breakpoint duy nhất ở 560px.
- Thông báo (`showAlert`), thanh tiến trình và kết quả QC thay đổi mà không có `aria-live`, nên trình đọc màn
  hình không nghe thấy.
- Nút Settings không có `aria-expanded` / `aria-controls`. `<progress>` không có nhãn.
- `styles.css` không xử lý `prefers-reduced-motion`. Theme CVAT thì đã xử lý.
- Trạng thái lỗi chỉ hiện chữ, không đưa ra cách khắc phục (thử lại, mở Settings).
- Các trang CVAT chưa kiểm tra theme: Cloud Storages, Organizations, Settings, form tạo task/project, modal.

## Giai đoạn 1: Dựng khung và giao diện (`apple-design`, `adapt`)

**Đầu vào:** chụp ảnh hiện trạng của dashboard ở drawer 1180px và 760px, ở tab riêng 375px, theme tối và sáng.
Ảnh lưu vào `docs/ui-baseline/`.

**Việc cần làm:**

1. Kiến trúc thông tin:
   - Header gồm tên task, job và một dòng trạng thái tổng (chưa chạy / đang chạy / có kết quả / đã upload).
   - Luồng chính Run → Review → Upload thành một stepper. Bước nào chưa tới thì thu gọn, không ẩn hẳn.
   - Auto QC và Review timing là công cụ phụ, xếp sau luồng chính.
   - Settings thành một sheet riêng, không chen vào luồng.
2. Bố cục theo độ rộng iframe. Dùng container query vì độ rộng do drawer quyết định, không phải viewport:
   - Dưới 640px: một cột.
   - Từ 640px: thẻ thống kê QC xếp lưới.
   - Từ 960px: hai cột, luồng chính bên trái, công cụ phụ bên phải.
3. Typography và phân cấp:
   - Thang chữ 12 / 13 / 14 / 16 / 20.
   - Dùng `font-variant-numeric: tabular-nums` cho các con số.
   - Phân cấp bằng ba lớp bề mặt page / card / raised. Không dùng màu để tạo phân cấp.
4. Kích thước vùng bấm: tối thiểu 32px với chuột. Với `@media (pointer: coarse)` thì tối thiểu 44px.
5. Tên task dài: cắt bằng `text-overflow` và có `title`, để vẫn xem được tên đầy đủ.

**Xong khi:**

- Bố cục không vỡ ở 320, 375, 760, 960 và 1180px, cả theme tối lẫn sáng.
- Mọi `id` mà `app.js` dùng vẫn còn.
- Chụp ảnh lại đúng các khung như phần đầu vào, để so trước và sau.

## Giai đoạn 2: Tương tác (`emil-design-eng`, `interaction-design`)

**Bảng trạng thái:** mỗi phần phải có đủ các trạng thái dưới đây, hoặc ghi rõ vì sao không cần.

| Phần | Idle | Disabled (có lý do) | Loading | Tiến trình | Thành công | Rỗng | Lỗi + cách sửa |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Nạp task | x | | skeleton dòng task | | | "Chưa có task" + ô nhập | Không kết nối được CVAT → mở Settings |
| Tải model | x | | | % tải | | | Tải lỗi → Thử lại |
| Run | x | lý do hiện cạnh nút | | %, bước, thời gian đã chạy | tóm tắt số hộp | | log gấp lại + Thử lại |
| Upload | | chưa có kết quả | nút bận, giữ nguyên độ rộng | | số hộp đã ghi + Reload CVAT | | lỗi + Undo |
| Undo upload | | | nút bận | | | | xác nhận trước khi chạy (hành động phá huỷ) |
| Auto QC | x | | nút bận | | thống kê + danh sách | "Không có vấn đề" | lỗi + Chạy lại |
| Review timing | x | | nút bận | | bảng | "Chưa có dữ liệu" | lỗi + Làm mới |

**Chuyển động:** mọi giá trị lấy từ token sẵn có.

- Nút khi nhấn: `scale(0.97)` trong 100ms. Không dùng cho thao tác lặp nhiều lần như bấm từng mục QC.
- Thông báo xuất hiện: opacity cộng dịch 4px, 150ms. Biến mất nhanh hơn, 100ms.
- Mở phần gấp: chuyển `grid-template-rows` từ `0fr` sang `1fr`, ngắt được giữa chừng.
- Thanh tiến trình: `transform: scaleX` thay cho `width`.
- Danh sách QC: stagger 20ms mỗi mục, tối đa 8 mục đầu.
- `prefers-reduced-motion: reduce`: bỏ dịch chuyển và scale, chỉ giữ đổi opacity.

**Xong khi:**

- Ô nào trong bảng trên cũng đã có trạng thái hiển thị thật. Kiểm tra bằng cách ép lỗi API trong trình duyệt.
- Không còn trạng thái nào chỉ được báo bằng chuyển động.

## Giai đoạn 3: Rà soát (`better-interface`, `better-accessibility`)

`better-interface` lần lượt nạp các skill accessibility → layout → writing → typography → colors → ui → motion,
rồi gộp kết quả thành một bảng, tối đa 15 phát hiện, xếp theo mức HIGH / MEDIUM / LOW.

**Phạm vi rà:**

1. Dashboard, cả trong drawer lẫn tab riêng.
2. Theme CVAT: header và nút đổi theme, drawer, trang danh sách, sidebar màn annotation, và các trang chưa
   kiểm tra ở phần Hiện trạng.

**Các lỗi chắc chắn phải xử lý** (là escalation trigger của `better-interface`):

- Control không có accessible name. Control không có focus ring hoặc không dùng được bằng bàn phím.
- Thông báo, tiến trình và kết quả QC chưa có `aria-live`.
- Thiếu `prefers-reduced-motion` trong `styles.css`.
- Độ tương phản của 6 tổ hợp theme (2 chế độ × 3 tone): chữ thân và chữ trên control phải đạt 4.5:1, viền
  control phải đạt 3:1.
- Mức độ QC (OK / Review / Poor) phải có chữ đi kèm màu. Chữ đã có; cần kiểm lại sau khi dựng lại.
- Bố cục phải còn dùng được ở 320px và khi zoom 200%.
- Undo upload là hành động phá huỷ, phải có xác nhận.

**Xong khi:**

- Báo cáo lưu ở `docs/ui-review-<ngày>.md`, sửa hết lỗi HIGH và MEDIUM, chạy lại review với kết quả `Approve`.
- Tự đi hết một lượt chỉ bằng bàn phím: Load task → Start → Upload → Run QC → bấm vào một vấn đề.

## Cách kiểm tra mỗi giai đoạn

- Build và deploy: `cvat-ui-integration/build-and-deploy.sh` (theme CVAT), rồi build lại image backend
  (dashboard).
- Kiểm trong browser pane:
  - Cửa sổ 1440px, mở drawer (iframe khoảng 1180px).
  - Cửa sổ 1024px (iframe khoảng 940px).
  - Tab riêng ở 768 và 375px.
  - Theme tối và sáng, ba tone.
  - Đổi theme ở CVAT khi drawer đang mở.
- Chạy test hiện có: `pytest tests/test_3d_platform_and_cvat_integration.py`. Test này phụ thuộc vào UI tĩnh.

## Thứ tự và cách gọi skill

Skill của dự án nằm trong `.claude/skills/` và được nạp khi mở session mới.

1. Giai đoạn 1: gọi `/apple-design` để định hướng, rồi `/adapt` cho phần responsive.
2. Giai đoạn 2: gọi `/interaction-design` để lập bảng trạng thái, rồi `/emil-design-eng` để soát lại từng
   chuyển động. Skill này bắt buộc review theo dạng bảng Before / After.
3. Giai đoạn 3: gọi `/better-interface` cho dashboard, sau đó cho theme CVAT. Muốn soát riêng accessibility
   thì gọi `/better-accessibility`.

Mỗi giai đoạn nên là một commit riêng, để dễ so sánh và hoàn tác.
