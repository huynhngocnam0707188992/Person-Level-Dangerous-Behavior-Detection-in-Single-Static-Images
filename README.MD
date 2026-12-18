# Phát hiện và Phân loại Đối tượng có Hành vi Nguy hiểm trong Ảnh đơn
**(Person-Level Dangerous Behavior Detection in Single Static Images)**

Đồ án môn học **Xử lý ảnh và Thị giác máy tính (`CS2203.26.1.CH.01`)** — Trường Đại học Công nghệ Thông tin, ĐHQG TP.HCM (UIT).

* **Học viên thực hiện:** Huỳnh Ngọc Nam (MSSV: `26848138`)
* **Giảng viên hướng dẫn:** TS. Mai Tiến Dũng
* **Thời gian:** Tháng 12/2026

---

## 1. Giới thiệu bài toán

Thay vì phân loại toàn bộ khung hình (Frame-level Classification) vốn thiếu thông tin định vị và dễ báo động giả, hệ thống giải quyết bài toán ở mức đối tượng (**Object Detection & Person-level Classification**) trên ảnh đơn tĩnh với **4 lớp hành vi**:

| ID | Tên nhãn | Mô tả |
| :-: | :--- | :--- |
| `0` | `fighting` | Đánh nhau tay không (xô xát, đấm đá, giằng co) |
| `1` | `armed_person` | Cầm hung khí lạnh (`knife`, `machete`, `sword`, `metal pipe`, `wooden stick`, `baton`, `hammer`, `axe`, ...). **Loại bỏ hoàn toàn súng đạn.** |
| `2` | `normal` | Hoạt động bình thường (đi bộ, đứng, ngồi, quan sát) |
| `3` | `other` | *Hard Negatives* — cầm vật dụng dễ gây nhầm lẫn (vợt tennis, gậy bóng chày, dao bếp, kéo, dụng cụ thể thao) |

---

## 2. Pipeline xây dựng dữ liệu (Chống rò rỉ dữ liệu)

Dữ liệu được tổng hợp từ **6 nguồn công khai**: `RWF-2000`, `SCVD`, `RLVS`, `UCF101`, `Weapon Detection Dataset` (Roboflow) và `MS COCO val2017`, xử lý qua 4 bước tự động:

1. **Keyframe Sampling & Lọc kích thước:** Trích xuất 5 mốc tỷ lệ `r ∈ {0.20, 0.35, 0.50, 0.65, 0.80}` cho mỗi video; loại bỏ các hộp người quá nhỏ có diện tích chuẩn hóa `A_norm < 0.0025` (tương đương `< 32×32 px` trên khung `640×640`).
2. **Two-Stream Auto-Labeling:**
   * **Luồng 1 (Person Detector):** `YOLO26s` (pretrained MS COCO), `τ_person = 0.35`.
   * **Luồng 2 (Open-Vocabulary Weapon Detector):** `YOLOWorld (yolov8s-worldv2)` với bộ từ khóa hung khí lạnh `Q_melee` (không có súng).
3. **Suy luận hình học không gian (Spatial-Geometric Harmonization):**
   * Mở rộng hộp bất đối xứng `[x1 - αw, y1 - αh, x2 + αw, y2 + 0.5αh]` (`α ∈ [0.18, 0.35]`).
   * `armed_person`: tâm hung khí nằm trong vùng mở rộng **hoặc** `IoA > 0.40` (ưu tiên khóa nhãn trước khi xét `fighting`).
   * `fighting`: cặp người thỏa mãn `IoU > 0.05` **và** `|cx_i - cx_k| / max(w_i, w_k) < 1.25` (hoặc cận cảnh `UCF101-Punch`).
   * `other`: `IoA > 0.35` cho mẫu COCO chứa dụng cụ dễ nhầm.
4. **DCT pHash & Stratified Split (80/10/10):** Khử trùng lặp bằng DCT pHash (`d_H <= 4`), chia tập phân tầng giữ nguyên **100% ảnh gốc** trên `val` và `test`. Chỉ thực hiện cắt giảm **65% ảnh thuần `normal`** và tăng cường dữ liệu (**Horizontal Flip + HSV lighting**) cho `armed_person` **trên tập `train`**.

### Thống kê bộ dữ liệu sau cân bằng

| Tập dữ liệu | Số ảnh | `fighting` | `armed_person` | `normal` | `other` | Tổng số Box |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 1.032 | 1.182 | 200 | 1.620 | 440 | **3.442** |
| **Val** | 150 | 141 | 6 | 312 | 46 | **505** |
| **Test** | 150 | 137 | 5 | 270 | 49 | **461** |
| **Tổng cộng** | **1.332** | **1.460** | **211** | **2.202** | **535** | **4.408** |

---

## 3. Kiến trúc mô hình & Hậu xử lý

* **Mô hình đề xuất (`M1_YOLO26s`):** `YOLO26s` ở độ phân giải đầu vào `800×800`, cơ chế **One-to-One Matching (NMS-free)**.
* **Siêu tham số huấn luyện chính:** `epochs=45`, `batch=16`, `patience=12`, `optimizer=AdamW`, `lr0=0.001`, `weight_decay=0.0005`, `cos_lr=True`, `warmup_epochs=3.0`, `mosaic=1.0`, `close_mosaic=10`.
* **Hậu xử lý (`deduplicate_person_boxes`):** Chấm điểm ưu tiên rủi ro `P_k = s_k + Δ_k` (`Δ_k = +0.10` cho `fighting` và `armed_person`), sau đó triệt tiêu hộp trùng liên lớp tại `IoU > 0.45`.

---

## 4. Kết quả thực nghiệm (tập Test — 150 ảnh, 461 box)

### 4.1. So sánh 5 mô hình (Chuẩn MS COCO `pycocotools`)

| Mô hình | Nhóm kiến trúc | mAP50:95 | mAP50 | AP75 | AP_S | AP_M | AP_L | AR100 | FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M4_YOLOWorld_ZeroShot` | Zero-shot Baseline | 0.2112 | 0.2598 | 0.2165 | 0.0524 | 0.1430 | 0.2524 | 0.4973 | 38.6 |
| `M3_RetinaNet` | One-stage (Anchor + NMS) | 0.4446 | 0.6283 | 0.4821 | 0.4271 | 0.4575 | 0.4550 | 0.7329 | 5.9 |
| `M2_FasterRCNN` | Two-stage (RPN + NMS) | 0.4713 | 0.6417 | 0.5203 | 0.4472 | 0.3928 | 0.5187 | 0.6689 | 4.4 |
| `M2_FasterRCNN_SoftNMS` | Two-stage + Soft-NMS | 0.4768 | 0.6434 | 0.5352 | 0.4464 | 0.3999 | 0.5254 | 0.6987 | 4.4 |
| **`M1_YOLO26s` (Đề xuất)** | **One-stage (NMS-free)** | **0.5412** | **0.6855** | **0.5515** | **0.7003** | **0.5211** | **0.5552** | **0.6557** | **47.8** |

> *Ghi chú:* Tốc độ FPS của `M1_YOLO26s` (47.8 FPS) và các mô hình đối chiếu được đo trực tiếp trên GPU kèm bước warm-up; phân bố kích thước Ground Truth tập Test là `S=28 | M=161 | L=272`.

### 4.2. Đánh giá chi tiết 4 lớp của `M1_YOLO26s` (`IoU = 0.50`)

| ID | Lớp | AP@0.50 | Precision | Recall | F1-score |
| :-: | :--- | :---: | :---: | :---: | :---: |
| `0` | `fighting` | 0.7596 | 0.7447 | 0.7600 | 0.7523 |
| `1` | `armed_person` | 0.6040 | 1.0000 | 0.6000 | 0.7500 |
| `2` | `normal` | 0.6350 | 0.6751 | 0.6900 | 0.6825 |
| `3` | `other` | 0.7433 | 0.7447 | 0.7100 | 0.7269 |
| — | **Macro Avg** | **0.6855** | **0.7911** | **0.6900** | **0.7279** |

### 4.3. Phân rã 6 nhóm lỗi TIDE (`conf ≥ 0.30`)

`TP = 325` | Tổng lỗi = `295`:
* **Missed:** 136 (46.1%)
* **Cls:** 92 (31.2%)
* **Bkgd:** 30 (10.2%)
* **Loc:** 25 (8.5%)
* **Cls+Loc:** 10 (3.4%)
* **Dup:** 2 (0.7%)

---

## 5. Cài đặt & Sử dụng

### Môi trường yêu cầu
* Python 3.x, PyTorch (khuyến nghị GPU CUDA)
* Thư viện chính:

```bash
pip install ultralytics ultralytics-thop imagehash ftfy regex opencv-python pycocotools gradio
pip install git+[https://github.com/ultralytics/CLIP.git](https://github.com/ultralytics/CLIP.git)