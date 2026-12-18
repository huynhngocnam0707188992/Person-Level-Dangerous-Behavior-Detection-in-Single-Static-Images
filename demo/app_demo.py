import os
import time
import cv2
import numpy as np
import torch
import gradio as gr
from PIL import Image
from ultralytics import YOLO

MODEL_PATH = "best.pt"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Không tìm thấy '{MODEL_PATH}' cùng thư mục với app_demo.py.")

DEVICE = 0 if torch.cuda.is_available() else "cpu"
DEVICE_NAME = torch.cuda.get_device_name(0) if DEVICE != "cpu" else "CPU"

model = YOLO(MODEL_PATH)
model.predict(np.zeros((640, 800, 3), dtype=np.uint8), conf=0.30, imgsz=800, device=DEVICE, half=False, verbose=False)

CLASS_META = {
    0: {"label": "DANH NHAU (fighting)", "color": (0, 0, 255), "danger": True},
    1: {"label": "CAM HUNG KHI (armed_person)", "color": (0, 100, 255), "danger": True},
    2: {"label": "BINH THUONG (normal)", "color": (0, 200, 0), "danger": False},
    3: {"label": "KHAC / THE THAO (other)", "color": (255, 180, 0), "danger": False},
}

def compute_iou(b1, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(a1 + a2 - inter, 1e-6)

def deduplicate_person_boxes(boxes, cids, confs, iou_merge=0.45):
    if len(boxes) == 0:
        return []
    items = []
    for b, c, s in zip(boxes, cids, confs):
        priority = float(s) + (0.10 if int(c) in [0, 1] else 0.0)
        items.append((b, int(c), float(s), priority))
    items.sort(key=lambda x: x[3], reverse=True)
    kept = []
    for b, c, s, _ in items:
        if any(compute_iou(b, kb) > iou_merge for kb, _, _ in kept):
            continue
        kept.append((b, c, s))
    return kept

def analyze_image(input_img, conf_thres, iou_thres):
    if input_img is None:
        return None, "Vui lòng tải lên một bức ảnh để phân tích.", []

    img_bgr = cv2.cvtColor(np.array(input_img), cv2.COLOR_RGB2BGR)
    t0 = time.perf_counter()
    res = model.predict(
        img_bgr,
        conf=conf_thres,
        iou=iou_thres,
        imgsz=800,
        agnostic_nms=True,
        device=DEVICE,
        half=False,
        verbose=False
    )[0]
    infer_ms = (time.perf_counter() - t0) * 1000.0

    vis = img_bgr.copy()
    rows = []
    danger_cnt = 0

    if res.boxes is not None and len(res.boxes) > 0:
        clean_dets = deduplicate_person_boxes(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.cls.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            iou_merge=iou_thres
        )
        for idx, (b, cid, conf) in enumerate(clean_dets, start=1):
            meta = CLASS_META.get(cid, {"label": f"Class {cid}", "color": (255, 255, 255), "danger": False})
            if meta["danger"]:
                danger_cnt += 1
            x1, y1, x2, y2 = map(int, b)
            color = meta["color"]
            tag = f"#{idx} {meta['label']} ({conf * 100:.1f}%)"

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
            cv2.rectangle(vis, (x1, max(y1 - th - 10, 0)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(vis, tag, (x1 + 3, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)

            rows.append([idx, meta["label"], f"{conf * 100:.1f}%", f"[{x1}, {y1}, {x2}, {y2}]",
                         "NGUY HIỂM" if meta["danger"] else "An toàn"])

    fps = 1000.0 / max(infer_ms, 1e-3)
    if danger_cnt > 0:
        status_md = (
            f"### CẢNH BÁO: PHÁT HIỆN {danger_cnt} ĐỐI TƯỢNG CÓ HÀNH VI NGUY HIỂM\n"
            f"- **Tổng số người phát hiện:** {len(rows)}\n"
            f"- **Thiết bị & Tốc độ (`imgsz=800`):** `{DEVICE_NAME}` — **{infer_ms:.1f} ms/ảnh ({fps:.1f} FPS)**"
        )
    elif len(rows) > 0:
        status_md = (
            f"### AN TOÀN: KHÔNG CÓ HÀNH VI NGUY HIỂM\n"
            f"- **Tổng số người phát hiện:** {len(rows)} (Bình thường / Hoạt động khác)\n"
            f"- **Thiết bị & Tốc độ (`imgsz=800`):** `{DEVICE_NAME}` — **{infer_ms:.1f} ms/ảnh ({fps:.1f} FPS)**"
        )
    else:
        status_md = (
            f"### KHÔNG PHÁT HIỆN ĐỐI TƯỢNG NGƯỜI TRONG ẢNH\n"
            f"- **Thiết bị & Tốc độ (`imgsz=800`):** `{DEVICE_NAME}` — **{infer_ms:.1f} ms/ảnh ({fps:.1f} FPS)**"
        )

    return Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)), status_md, rows

with gr.Blocks(title="Hệ Thống Phát Hiện Hành Vi Nguy Hiểm (YOLO26s)") as demo:
    gr.Markdown(
        "# Phát Hiện Đối Tượng Có Hành Vi Nguy Hiểm Trong Ảnh (YOLO26s - 800px)\n"
        "Phân loại hộp giới hạn cấp cá nhân cho 4 nhóm: "
        "**Đánh nhau (`fighting`)**, **Cầm hung khí (`armed_person`)**, "
        "**Bình thường (`normal`)**, và **Hoạt động khác (`other`)**."
    )
    with gr.Row():
        with gr.Column(scale=1):
            in_img = gr.Image(type="pil", label="Ảnh đầu vào")
            conf_sl = gr.Slider(0.10, 0.90, value=0.25, step=0.05, label="Ngưỡng độ tin cậy (Confidence)")
            iou_sl = gr.Slider(0.10, 0.90, value=0.45, step=0.05, label="Ngưỡng gộp hộp trùng (IoU)")
            btn = gr.Button("Phân tích ảnh", variant="primary")
        with gr.Column(scale=1):
            out_img = gr.Image(type="pil", label="Kết quả phát hiện")
            out_md = gr.Markdown("### Sẵn sàng phân tích...")

    out_tbl = gr.Dataframe(
        headers=["STT", "Nhãn hành vi", "Độ tin cậy", "Tọa độ [x1, y1, x2, y2]", "Đánh giá"],
        label="Chi tiết các đối tượng được nhận diện trong ảnh"
    )
    btn.click(fn=analyze_image, inputs=[in_img, conf_sl, iou_sl], outputs=[out_img, out_md, out_tbl])

if __name__ == "__main__":
    demo.launch(inbrowser=True)