# Tracking và gộp hộp giữa các camera

Tài liệu này mô tả hai bước nằm giữa "fit hộp trong từng frame" và "ghi prelabel vào CVAT":
gộp các hộp trùng nhau trong cùng một frame, rồi nối hộp qua các frame thành track.
Code: `app/modules/lidar_3d/nuscenes_tracker.py` và `app/modules/lidar_3d/track_anchor_refiner.py`.

## 1. Gộp hộp trùng trong một frame

Một vật nằm trong vùng nhìn của hai camera sẽ có hai bbox 2D, hai frustum và hai hộp 3D.
Hàm `apply_strict_non_overlap_nms` giữ lại một hộp cho mỗi vật.

1. **Xếp hạng hộp.** Hộp có điểm LiDAR đứng trước hộp chỉ dựa vào ảnh. Trong cùng nhóm, hộp có
   độ tin cậy cao hơn đứng trước; hộp đã khớp với track từ 2 frame trở lên được cộng thêm 0.15.
2. **Duyệt từ trên xuống**, mỗi hộp so với các hộp đã giữ bằng độ chồng nhìn từ trên xuống
   (`bev_oriented_overlap`, tính trên hình chữ nhật xoay):
   - IoU = phần giao / phần hợp.
   - IoS = phần giao / diện tích hộp nhỏ hơn, để bắt trường hợp hộp nhỏ nằm gọn trong hộp lớn.
3. **Ngưỡng loại theo cặp class:**

| Cặp | Loại khi |
| --- | --- |
| Hai xe cùng class | IoU ≥ 0.08 hoặc IoS ≥ 0.22 (`nms_bev_iou_same`, `nms_bev_ios_same`) |
| Hai xe khác class (car và truck…) | IoU ≥ 0.08 hoặc IoS ≥ 0.25 (`nms_bev_iou_cross`, `nms_bev_ios_cross`) |
| Hai xe 2 bánh | IoU ≥ 0.15 hoặc IoS ≥ 0.35 |
| Người, cone, barrier nằm trong xe | tâm nằm trong 92% đáy xe, hoặc IoS ≥ 0.50 |
| Hai người / hai cone | IoU ≥ 0.20, IoS ≥ 0.45, hoặc hai tâm cách nhau < 0.40 m |

Ngưỡng của xe thấp vì hai chiếc xe thật không thể chồng lên nhau; người đứng sát nhau thì có thể,
nên ngưỡng của người cao hơn.

## 2. Nối hộp qua các frame (tracking)

`NuScenesGlobalTracker.refine_sequence` chạy trên cả chuỗi frame.

1. **Đổi sang toạ độ thế giới.** Mỗi hộp được đổi từ toạ độ LiDAR sang toạ độ thế giới bằng pose của
   xe (`T_lidar_to_global`; với dữ liệu không có pose thì dùng ego-motion ước lượng từ point cloud).
   Nhờ vậy xe đứng yên vẫn đứng yên dù xe thu dữ liệu đang chạy.
2. **Dự đoán vị trí.** Mỗi track đang mở dự đoán vị trí ở frame mới bằng vận tốc không đổi:
   `vị trí cuối + vận tốc × Δt`. Vận tốc được làm mượt: `0.65 × vận tốc mới + 0.35 × vận tốc cũ`.
3. **Ghép bằng thuật toán Hungarian, theo nhóm class.** Chỉ ghép trong cùng nhóm (xe, xe 2 bánh,
   người, cone, barrier). Chi phí của một cặp = `khoảng cách tâm − 1.5 × IoU`. Cặp xa hơn ngưỡng thì
   không được ghép:

| Nhóm | Ngưỡng ghép |
| --- | --- |
| Xe | 3.5 m |
| Xe 2 bánh | 2.2 m |
| Người | 1.5 m |
| Cone, barrier | 1.2 m |

   Ngưỡng nới thêm 35% cho mỗi frame track bị mất, để bắt lại vật vừa bị che.
4. **Vòng đời track.** Track không ghép được tối đa `max_track_age` = 3 frame thì đóng. Hộp không
   ghép với track nào mở một track mới với ID mới.
5. **Làm mượt từng track** (`_refine_single_track`):
   - Class của track = class được bỏ phiếu nhiều nhất, có trọng số theo số điểm và độ tin cậy.
   - Track được coi là đứng yên khi tổng dịch chuyển < 0.8 m và tốc độ trung vị < 0.45 m/s. Với track
     đứng yên, hướng được khoá theo đồng thuận của mọi frame (tính trên góc nhân đôi để coi hướng
     ngược 180° là cùng một trục), giúp loại các lần lật 90° hoặc 180° lẻ tẻ.
   - Vị trí được làm mượt bằng bộ làm mượt RTS (Kalman chạy xuôi rồi chạy ngược).
   - Lỗ hổng tối đa 2 frame được lấp bằng nội suy.
6. **Gộp track trùng.** Hai track cùng nhóm trùng nhau trên ≥ 50% số frame cùng xuất hiện (xe: tâm
   cách < 1.3 m, nhóm khác: < 0.55 m) thì giữ track nặng ký hơn.
7. **Lọc lần cuối** bằng bước gộp hộp ở mục 1, có tính số lần track đã khớp.

## 3. Tinh chỉnh theo frame neo

`refine_tracks_with_anchor_frame` chạy sau tracking:

- Với mỗi track, chọn frame "neo" nhìn rõ vật nhất (nhiều điểm, đủ mặt, gần cảm biến, độ tin cậy cao,
  kích thước hợp lý).
- Lấy kích thước (dài, rộng, cao), class và hướng của frame neo áp cho cả track, vì kích thước một vật
  không đổi theo thời gian.
- Đặt lại tâm từng frame bám theo mặt hướng về cảm biến và giữ đáy hộp trên mặt đất.

## 4. Đo

- `evaluate_temporal_and_overlap` (`nuscenes_eval.py`) đếm số cặp xe còn chồng nhau sau gộp và độ
  nhảy hướng của xe đứng yên giữa hai frame liên tiếp.
- `evaluate_nuscenes` báo tỷ lệ lật 180° theo class, theo khoảng cách và riêng cho vật đứng yên.
- Auto QC (`qc_rules.py`, luật `track_flip`) bắt các lần hướng nhảy hơn 150° trong cùng một track trên
  nhãn đã duyệt.
