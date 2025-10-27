import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import threading
import numpy as np
import math
import csv

# ---------- Cấu hình ----------
MODEL_PATH = "traffic_violation_v2/weights/violation.pt"
CONF_THRESHOLD = 0.35
DISPLAY_MAX_W = 900
DISPLAY_MAX_H = 720

CLASSES = ["btrl", "bus", "car", "green", "helmet", "motorbike", "no_helmet", "red", "yellow"]
VEHICLE_CLASSES = {"bus", "car", "motorbike"}
NO_HELMET_CLASS = "no_helmet"
RED_CLASS = "red"
BTRL_CLASS = "btrl"  

# ---------- Hàm detect stop line ----------
def detect_stop_line_y(frame, canny_thresh1=50, canny_thresh2=150, hough_thresh=80):
    h, w = frame.shape[:2]
    roi = frame[int(h*0.5):, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    g = clahe.apply(gray)
    _, th = cv2.threshold(g, 200, 255, cv2.THRESH_BINARY)
    edges = cv2.Canny(th, canny_thresh1, canny_thresh2)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, hough_thresh,
                            minLineLength=50, maxLineGap=20)
    if lines is None:
        return None
    horiz_ys = []
    for x1, y1, x2, y2 in lines.reshape(-1,4):
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0:
            continue
        slope = abs(dy / dx)
        if slope < 0.3 and abs(y1 - y2) < 20:
            horiz_ys.append((y1 + y2)//2 + int(h*0.5))
    if not horiz_ys:
        return None
    return int(np.median(horiz_ys))

# ---------- Centroid tracker ----------
class CentroidTracker:
    def __init__(self, max_distance=50, max_lost=7):
        self.next_object_id = 0
        self.objects = dict()
        self.lost = dict()
        self.max_distance = max_distance
        self.max_lost = max_lost
        self.history = dict()
    def update(self, detections):
        if len(detections) == 0:
            for oid in list(self.lost.keys()):
                self.lost[oid] += 1
            for oid in list(self.lost.keys()):
                if self.lost[oid] > self.max_lost:
                    self.unregister(oid)
            return self.objects
        if len(self.objects) == 0:
            for c in detections:
                self.register(c)
            return self.objects
        object_ids = list(self.objects.keys())
        object_centroids = [self.objects[oid] for oid in object_ids]
        D = np.zeros((len(object_centroids), len(detections)), dtype=float)
        for i, oc in enumerate(object_centroids):
            for j, dc in enumerate(detections):
                D[i, j] = math.hypot(oc[0] - dc[0], oc[1] - dc[1])
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]
        assigned_rows = set()
        assigned_cols = set()
        for r, c in zip(rows, cols):
            if r in assigned_rows or c in assigned_cols:
                continue
            if D[r, c] > self.max_distance:
                continue
            oid = object_ids[r]
            self.objects[oid] = detections[c]
            self.lost[oid] = 0
            self.history.setdefault(oid, []).append(detections[c])
            assigned_rows.add(r)
            assigned_cols.add(c)
        for j in range(len(detections)):
            if j not in assigned_cols:
                self.register(detections[j])
        for i in range(len(object_centroids)):
            if i not in assigned_rows:
                oid = object_ids[i]
                self.lost[oid] = self.lost.get(oid, 0) + 1
                if self.lost[oid] > self.max_lost:
                    self.unregister(oid)
        return self.objects
    def register(self, centroid):
        oid = self.next_object_id
        self.next_object_id += 1
        self.objects[oid] = centroid
        self.lost[oid] = 0
        self.history[oid] = [centroid]
    def unregister(self, oid):
        if oid in self.objects:
            del self.objects[oid]
        if oid in self.lost:
            del self.lost[oid]
        if oid in self.history:
            del self.history[oid]
    def get_history(self, oid):
        return self.history.get(oid, [])

# ---------- App ----------
class TrafficViolationApp:
    def __init__(self, root):
        self.root = root
        root.title("Traffic Violation ")
        container = tk.Frame(root)
        container.pack(fill="both", expand=True)
        left = tk.Frame(container)
        left.pack(side="left", padx=6, pady=6)
        right = tk.Frame(container)
        right.pack(side="right", padx=6, pady=6, fill="y")
        btn_frame = tk.Frame(left)
        btn_frame.pack(anchor="nw")

        self.btn_image = tk.Button(btn_frame, text="Chọn ảnh", command=self.select_image)
        self.btn_image.pack(side="left", padx=4)
        self.btn_video = tk.Button(btn_frame, text="Chọn video", command=self.select_video)
        self.btn_video.pack(side="left", padx=4)
        self.btn_stop = tk.Button(btn_frame, text="Dừng", command=self.stop_video, state="disabled")
        self.btn_stop.pack(side="left", padx=4)
        self.btn_export_csv = tk.Button(btn_frame, text="Xuất CSV", command=self.export_csv)
        self.btn_export_csv.pack(side="left", padx=4)

        self.status_label = tk.Label(left, text="Trạng thái: Chưa mở file", font=("Arial", 12))
        self.status_label.pack(anchor="w", pady=4)
        self.panel = tk.Label(left)
        self.panel.pack()
        tk.Label(right, text="Báo cáo vi phạm", font=("Arial", 12, "bold")).pack(anchor="nw")
        columns = ("time", "type", "vehicle_class", "id")
        self.tree = ttk.Treeview(right, columns=columns, show="headings", height=20)
        for col, text in zip(columns, ["Thời gian", "Loại vi phạm", "Phương tiện", "ID"]):
            self.tree.heading(col, text=text)
        self.tree.column("time", width=80)
        self.tree.column("type", width=180)
        self.tree.column("vehicle_class", width=100)
        self.tree.column("id", width=50)
        self.tree.pack(fill="y", expand=True)

        self.model = YOLO(MODEL_PATH)
        self.tracker = CentroidTracker(max_distance=70, max_lost=10)
        self.line_y = None
        self.running = False
        self.cap = None

    def export_csv(self):
        if not self.tree.get_children():
            messagebox.showinfo("Thông báo", "Không có dữ liệu để xuất")
            return
        fp = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            title="Lưu báo cáo vi phạm"
        )
        if not fp:
            return
        with open(fp, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Thời gian", "Loại vi phạm", "Phương tiện", "ID"])
            for iid in self.tree.get_children():
                row = self.tree.item(iid, "values")
                writer.writerow(row)
        messagebox.showinfo("Thành công", f"Đã lưu báo cáo vi phạm vào:\n{fp}")

    def select_image(self):
        fp = filedialog.askopenfilename(filetypes=[("Images", "*.jpg;*.png;*.jpeg")])
        if not fp:
            return
        self.stop_video()
        img = cv2.imread(fp)
        annotated, violations = self.process_frame(img, frame_idx=0, fps=1.0)
        self.show_image(annotated)
        self.status_label.config(text="Kết quả (ảnh): " + (", ".join(violations) if violations else "Không có vi phạm"))

    def select_video(self):
        fp = filedialog.askopenfilename(filetypes=[("Videos", "*.mp4;*.avi;*.mov;*.mkv")])
        if not fp:
            return
        self.stop_video()
        self.cap = cv2.VideoCapture(fp)
        if not self.cap.isOpened():
            messagebox.showerror("Lỗi", "Không mở được video")
            return
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or math.isnan(fps):
            fps = 25.0
        self.fps = fps
        self.frame_idx = 0
        self.status_label.config(text=f"Đang phát: {fp}  (fps: {int(self.fps)})")
        self.running = True
        self.btn_stop.config(state="normal")
        threading.Thread(target=self._video_loop, daemon=True).start()

    def stop_video(self):
        self.running = False
        if self.cap:
            try:
                self.cap.release()
            except:
                pass
            self.cap = None
        self.btn_stop.config(state="disabled")
        self.status_label.config(text="Đã dừng")

    def _video_loop(self):
        self.tracker = CentroidTracker(max_distance=70, max_lost=10)
        for i in self.tree.get_children():
            self.tree.delete(i)
        while self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            self.frame_idx += 1
            annotated, violations = self.process_frame(frame, frame_idx=self.frame_idx, fps=self.fps)
            self.show_image(annotated)
            current_time = self.format_time(self.frame_idx / self.fps)
            self.status_label.config(text=f"Thời gian {current_time} - " + (f"Vi phạm: {', '.join(violations)}" if violations else "Không vi phạm"))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        self.stop_video()

    def process_frame(self, frame, frame_idx=0, fps=25.0):
        img = frame.copy()
        h, w = img.shape[:2]
        if self.line_y is None or frame_idx % int(fps) == 0:
            detected_y = detect_stop_line_y(img)
            if detected_y is not None:
                self.line_y = detected_y
            elif self.line_y is None:
                self.line_y = int(h * 0.7)

        results = self.model(img, conf=CONF_THRESHOLD, verbose=False)
        dets = []
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                if conf < CONF_THRESHOLD:
                    continue
                label = CLASSES[cls_id] if cls_id < len(CLASSES) else f"cls{cls_id}"
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                dets.append((label, conf, (x1, y1, x2, y2)))

        annotated = img.copy()
        cv2.line(annotated, (0, self.line_y), (w, self.line_y), (0, 0, 255), 2)

        centroids = []
        bbox_by_centroid = {}
        class_by_centroid = {}
        for (label, conf, (x1, y1, x2, y2)) in dets:
            cx, cy = (x1 + x2)//2, (y1 + y2)//2
            centroids.append((cx, cy))
            bbox_by_centroid[(cx, cy)] = (x1, y1, x2, y2)
            class_by_centroid[(cx, cy)] = label

        objects = self.tracker.update(centroids)
        violations_this_frame = []
        current_time = self.format_time(frame_idx / fps if fps > 0 else 0)
        red_present = any(label == RED_CLASS for (label, _, _) in dets)

        for (label, conf, (x1, y1, x2, y2)) in dets:
            color = (0, 255, 0)
            if label == RED_CLASS:
                color = (0, 0, 255)
            elif label == NO_HELMET_CLASS:
                color = (0, 165, 255)
            elif label == BTRL_CLASS:
                color = (255, 0, 0)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, f"{label} {conf:.2f}", (x1, max(10, y1-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

        for oid, centroid in objects.items():
            hx, hy = centroid
            matched_label = None
            if (hx, hy) in class_by_centroid:
                matched_label = class_by_centroid[(hx, hy)]
            else:
                min_d, sel = 1e9, None
                for (cx, cy), lab in class_by_centroid.items():
                    d = math.hypot(hx-cx, hy-cy)
                    if d < min_d:
                        min_d, sel = d, (cx, cy)
                if sel and min_d < 80:
                    matched_label = class_by_centroid[sel]

            cv2.putText(annotated, f"ID:{oid}", (hx+6, hy-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            cv2.circle(annotated, (hx, hy), 3, (255, 255, 0), -1)

            if matched_label in VEHICLE_CLASSES:
                history = self.tracker.get_history(oid)
                if len(history) >= 2:
                    prev_y, cur_y = history[-2][1], history[-1][1]
                    crossed = (prev_y < self.line_y and cur_y >= self.line_y) or (prev_y > self.line_y and cur_y <= self.line_y)
                    if crossed and red_present:
                        already = any(vals[0] == current_time and vals[2] == matched_label and vals[3] == str(oid)
                                      for iid in self.tree.get_children()
                                      for vals in [self.tree.item(iid, "values")])
                        if not already:
                            self.tree.insert("", "end", values=(current_time, "Vi phạm vượt đèn đỏ", matched_label, oid))
                            violations_this_frame.append("Vi phạm vượt đèn đỏ")

            if matched_label == NO_HELMET_CLASS:
                already = any(vals[0] == current_time and vals[1] == "Vi phạm không đội mũ" and vals[3] == str(oid)
                              for iid in self.tree.get_children()
                              for vals in [self.tree.item(iid, "values")])
                if not already:
                    self.tree.insert("", "end", values=(current_time, "Vi phạm không đội mũ", matched_label, oid))
                    violations_this_frame.append("Vi phạm không đội mũ")

            if matched_label == BTRL_CLASS:
                already = any(vals[0] == current_time and vals[1] == "Phương tiện vi phạm" and vals[3] == str(oid)
                              for iid in self.tree.get_children()
                              for vals in [self.tree.item(iid, "values")])
                if not already:
                    self.tree.insert("", "end", values=(current_time, "Phương tiện vi phạm", matched_label, oid))
                    violations_this_frame.append("Phương tiện vi phạm")

        return annotated, violations_this_frame

    def show_image(self, img_cv2):
        img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_pil.thumbnail((DISPLAY_MAX_W, DISPLAY_MAX_H), Image.LANCZOS)
        imgtk = ImageTk.PhotoImage(img_pil)
        self.panel.configure(image=imgtk)
        self.panel.image = imgtk

    def format_time(self, seconds):
        seconds = max(0, int(seconds))
        return f"{seconds//60:02d}:{seconds%60:02d}"

if __name__ == "__main__":
    root = tk.Tk()
    app = TrafficViolationApp(root)
    root.mainloop()
