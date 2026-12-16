"""Tkinter dashboard for Phase Your Moon (dark, astronomy-inspired theme)."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.detector import DetectionResult, ModelNotFoundError, MoonDetector
from src.image_detection import InvalidImageError, detect_image, write_image
from src.utils import (DATA_YAML, IMAGES_OUT, NO_MOON_MESSAGE, class_names_from_yaml,
                       ensure_output_dirs, load_yaml, timestamp)
from src.video_detection import UnsupportedVideoError, VideoSession
from src.webcam_detection import CameraError, Webcam

BG, PANEL, ACCENT, HOVER = "#0a1128", "#111d40", "#2f5fa7", "#4177c4"
TEXT, MUTED, GOOD, WARN = "#ffffff", "#9fb3d9", "#7be0a6", "#ffb86b"
VIEW_W, VIEW_H = 470, 340


class Dashboard:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.detector: Optional[MoonDetector] = None
        self.session: Optional[VideoSession] = None
        self.video_events: Optional[queue.Queue] = None
        self.video_stop_event: Optional[threading.Event] = None
        self.video_thread: Optional[threading.Thread] = None
        self.camera: Optional[Webcam] = None
        self.after_id: Optional[str] = None
        self.last_frame: Optional[np.ndarray] = None
        self.annotated: Optional[np.ndarray] = None
        self.source_name = "result"

        root.title("Phase Your Moon")
        root.configure(bg=BG)
        root.geometry("1060x760")
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.v_model = tk.StringVar(value="Loading model...")
        self.v_phase = tk.StringVar(value="-")
        self.v_conf = tk.StringVar(value="-")
        self.v_count = tk.StringVar(value="-")
        self.v_status = tk.StringVar(value="Choose an image, video or webcam test.")
        self.v_time = tk.StringVar(value="-")
        self.save_video = tk.BooleanVar(value=True)
        self.num_classes = self._count_classes()

        self._build_header()
        self._build_body()
        root.after(200, self._load_model)

    # ---------- layout ----------
    def _count_classes(self) -> int:
        try:
            return len(class_names_from_yaml(load_yaml(DATA_YAML)))
        except Exception:
            return 8

    def _button(self, parent, text, command, state=tk.NORMAL):
        btn = tk.Button(parent, text=text, command=command, bg=ACCENT, fg=TEXT,
                        activebackground=HOVER, activeforeground=TEXT, relief=tk.FLAT,
                        font=("Segoe UI", 11, "bold"), padx=14, pady=8, cursor="hand2",
                        state=state, disabledforeground=MUTED)
        btn.bind("<Enter>", lambda _e: btn["state"] == tk.NORMAL and btn.configure(bg=HOVER))
        btn.bind("<Leave>", lambda _e: btn.configure(bg=ACCENT))
        return btn

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill=tk.X, padx=20, pady=(16, 6))
        logo = tk.Canvas(header, width=64, height=64, bg=BG, highlightthickness=0)
        logo.create_oval(6, 6, 58, 58, fill="#f4f1de", outline="")
        logo.create_oval(20, 2, 70, 54, fill=BG, outline="")  # crescent cut-out
        logo.pack(side=tk.LEFT, padx=(0, 14))
        titles = tk.Frame(header, bg=BG)
        titles.pack(side=tk.LEFT)
        tk.Label(titles, text="Phase Your Moon", bg=BG, fg=TEXT,
                 font=("Segoe UI", 24, "bold")).pack(anchor="w")
        tk.Label(titles, text="Moon phase detection with a custom-trained YOLOv8 model and OpenCV",
                 bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w")
        info = tk.Frame(header, bg=PANEL, padx=14, pady=8)
        info.pack(side=tk.RIGHT)
        tk.Label(info, text=f"Supported classes: {self.num_classes}", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 10, "bold")).pack(anchor="e")
        self.lbl_model = tk.Label(info, textvariable=self.v_model, bg=PANEL, fg=WARN,
                                  font=("Segoe UI", 10), wraplength=280, justify="right")
        self.lbl_model.pack(anchor="e")

    def _build_body(self) -> None:
        buttons = tk.Frame(self.root, bg=BG)
        buttons.pack(fill=tk.X, padx=20, pady=8)
        self._button(buttons, "Image Detection", self.on_image).pack(side=tk.LEFT, padx=(0, 8))
        self._button(buttons, "Video Detection", self.on_video).pack(side=tk.LEFT, padx=8)
        self._button(buttons, "Webcam Test (optional)", self.on_webcam).pack(side=tk.LEFT, padx=8)
        self.btn_capture = self._button(buttons, "Capture & Detect",
                                        self.on_capture, tk.DISABLED)
        self.btn_capture.pack(side=tk.LEFT, padx=8)
        self.btn_stop = self._button(buttons, "Stop", self.stop_all, tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=8)
        self._button(buttons, "Save Annotated Image", self.on_save).pack(side=tk.LEFT, padx=8)
        tk.Checkbutton(buttons, text="Save annotated video", variable=self.save_video,
                       bg=BG, fg=MUTED, selectcolor=PANEL, activebackground=BG,
                       activeforeground=TEXT).pack(side=tk.LEFT, padx=8)

        views = tk.Frame(self.root, bg=BG)
        views.pack(padx=20, pady=6)
        self.view_orig = self._view(views, "Original", 0)
        self.view_ann = self._view(views, "Annotated", 1)

        results = tk.Frame(self.root, bg=PANEL, padx=16, pady=12)
        results.pack(fill=tk.X, padx=20, pady=8)
        tk.Label(results, text="Detection Results", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 13, "bold")).grid(row=0, column=0, sticky="w", columnspan=4)
        rows = [("Detected moon phase", self.v_phase), ("Confidence", self.v_conf),
                ("Objects detected", self.v_count), ("Processing time", self.v_time)]
        for i, (name, var) in enumerate(rows):
            tk.Label(results, text=name, bg=PANEL, fg=MUTED, font=("Segoe UI", 10)
                     ).grid(row=1 + i // 2, column=(i % 2) * 2, sticky="w", padx=(0, 8), pady=2)
            tk.Label(results, textvariable=var, bg=PANEL, fg=TEXT, font=("Segoe UI", 11, "bold")
                     ).grid(row=1 + i // 2, column=(i % 2) * 2 + 1, sticky="w", padx=(0, 40))
        tk.Label(results, text="Status", bg=PANEL, fg=MUTED, font=("Segoe UI", 10)
                 ).grid(row=3, column=0, sticky="w", pady=(6, 0))
        tk.Label(results, textvariable=self.v_status, bg=PANEL, fg=GOOD, font=("Segoe UI", 11, "bold"),
                 wraplength=800, justify="left").grid(row=3, column=1, columnspan=3, sticky="w", pady=(6, 0))
        tk.Label(self.root, text="Webcam mode is an optional test: an ordinary webcam cannot reliably "
                 "photograph the real moon. Use a suitable camera, or upload a moon photo instead.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 9), wraplength=1000).pack(pady=(0, 8))

    def _view(self, parent, title: str, col: int) -> tk.Label:
        frame = tk.Frame(parent, bg=PANEL)
        frame.grid(row=0, column=col, padx=10)
        tk.Label(frame, text=title, bg=PANEL, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(pady=4)
        holder = tk.Frame(frame, bg="black", width=VIEW_W, height=VIEW_H)
        holder.pack_propagate(False)
        holder.pack(padx=6, pady=(0, 6))
        label = tk.Label(holder, bg="black")
        label.pack(expand=True)
        return label

    # ---------- helpers ----------
    def _load_model(self) -> None:
        try:
            self.detector = MoonDetector()
            self.v_model.set(f"Model ready: {self.detector.weights_path.name}")
            self.lbl_model.configure(fg=GOOD)
            self.num_classes = len(self.detector.class_names)
        except ModelNotFoundError as exc:
            self.v_model.set("Model not found - train first")
            self.lbl_model.configure(fg=WARN)
            self.v_status.set(str(exc))
        except Exception as exc:  # corrupt weights, missing ultralytics, ...
            self.v_model.set("Model failed to load")
            self.lbl_model.configure(fg=WARN)
            self.v_status.set(f"Model error: {exc}")

    def _require_model(self) -> bool:
        if self.video_thread is not None and self.video_thread.is_alive():
            self.v_status.set("Wait for the current video frame to finish before starting another detection.")
            return False
        if self.video_thread is not None:
            self.video_thread.join()
            self.video_thread = None
        if self.detector is None:
            messagebox.showwarning("Model not loaded",
                                   "No trained model is loaded.\n"
                                   "Run `python -m src.train` and place best.pt in models/.")
            return False
        return True

    def _show(self, label: tk.Label, bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((VIEW_W, VIEW_H))
        photo = ImageTk.PhotoImage(image)
        label.configure(image=photo)
        label.image = photo  # keep a reference

    def _display(self, original: np.ndarray, result: DetectionResult) -> None:
        self.annotated = result.annotated
        self._show(self.view_orig, original)
        self._show(self.view_ann, result.annotated)
        top = result.top
        self.v_count.set(str(result.count))
        self.v_time.set(f"{result.elapsed_ms:.0f} ms")
        if top is None:
            self.v_phase.set("-")
            self.v_conf.set("-")
        else:
            self.v_phase.set(top.label)
            self.v_conf.set(f"{top.confidence * 100:.1f}%")
        self.v_status.set(result.status)

    def stop_all(self) -> None:
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.video_stop_event is not None:
            self.video_stop_event.set()
        if self.video_thread is not None and self.video_thread.is_alive():
            self.btn_capture.configure(state=tk.DISABLED)
            self.btn_stop.configure(state=tk.DISABLED)
            self.v_status.set("Stopping video after the current frame...")
            self.after_id = self.root.after(20, self._video_step)
            return
        if self.session:
            self.session.close()
            self.session = None
        self.video_events = None
        self.video_stop_event = None
        self.video_thread = None
        if self.camera:
            self.camera.release()
            self.camera = None
        self.btn_capture.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.DISABLED)

    # ---------- image ----------
    def on_image(self) -> None:
        if not self._require_model():
            return
        self.stop_all()
        path = filedialog.askopenfilename(title="Select an image",
                                          filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if not path:
            return
        try:
            original, result = detect_image(self.detector, path)
        except InvalidImageError as exc:
            messagebox.showerror("Invalid image", str(exc))
            return
        except Exception as exc:
            messagebox.showerror("Detection error", str(exc))
            return
        self.source_name = Path(path).stem
        self._display(original, result)

    # ---------- video ----------
    def on_video(self) -> None:
        if not self._require_model():
            return
        self.stop_all()
        path = filedialog.askopenfilename(
            title="Select a video", filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return
        try:
            self.session = VideoSession(self.detector, path, save=self.save_video.get())
        except UnsupportedVideoError as exc:
            messagebox.showerror("Video error", str(exc))
            return
        self.source_name = Path(path).stem
        self.video_events = queue.Queue(maxsize=1)
        self.video_stop_event = threading.Event()
        self.video_thread = threading.Thread(
            target=self._video_worker,
            args=(self.session, self.video_events, self.video_stop_event),
            daemon=True,
        )
        self.btn_stop.configure(state=tk.NORMAL)
        self.video_thread.start()
        self._video_step()

    @staticmethod
    def _publish_video_terminal(events: queue.Queue, event: tuple,
                                stop_event: threading.Event) -> None:
        while True:
            try:
                events.put(event, timeout=0.1)
                return
            except queue.Full:
                if stop_event.is_set():
                    try:
                        events.get_nowait()
                    except queue.Empty:
                        pass

    @classmethod
    def _video_worker(cls, session: VideoSession, events: queue.Queue,
                      stop_event: threading.Event) -> None:
        terminal = ("finished", session.output_path)
        frame_iter = session.frames()
        try:
            while not stop_event.is_set():
                try:
                    item = next(frame_iter)
                except StopIteration:
                    break
                if stop_event.is_set():
                    terminal = ("stopped", session.output_path)
                    break
                while not stop_event.is_set():
                    try:
                        events.put(("frame", item), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                else:
                    terminal = ("stopped", session.output_path)
                    break
        except Exception as exc:
            terminal = ("error", exc)
        finally:
            frame_iter.close()
            session.close()
        if stop_event.is_set() and terminal[0] == "finished":
            terminal = ("stopped", session.output_path)
        cls._publish_video_terminal(events, terminal, stop_event)

    def _video_step(self) -> None:
        if self.video_events is None:
            return
        try:
            kind, payload = self.video_events.get_nowait()
        except queue.Empty:
            self.after_id = self.root.after(20, self._video_step)
            return

        if kind == "frame":
            if self.video_stop_event is not None and self.video_stop_event.is_set():
                self.after_id = self.root.after(20, self._video_step)
                return
            frame, result, index, total = payload
            self._display(frame, result)
            if result.count == 0:
                self.v_status.set(f"Frame {index}/{total or '?'} - {NO_MOON_MESSAGE}")
            else:
                self.v_status.set(f"Frame {index}/{total or '?'} - {result.status}")
            self.after_id = self.root.after(1, self._video_step)
        elif kind == "error":
            self.session = None
            self.video_events = None
            self.video_stop_event = None
            if self.video_thread is not None:
                self.video_thread.join(timeout=0.1)
                if not self.video_thread.is_alive():
                    self.video_thread = None
            self.btn_stop.configure(state=tk.DISABLED)
            self.v_status.set(f"Video error: {payload}")
            messagebox.showerror("Video error", str(payload))
        else:
            saved = payload
            self.session = None
            self.video_events = None
            self.video_stop_event = None
            if self.video_thread is not None:
                self.video_thread.join(timeout=0.1)
                if not self.video_thread.is_alive():
                    self.video_thread = None
            self.btn_stop.configure(state=tk.DISABLED)
            msg = "Video stopped." if kind == "stopped" else "Video finished."
            if saved:
                msg += f" Saved to {saved}"
            self.v_status.set(msg)

    # ---------- webcam ----------
    def on_webcam(self) -> None:
        if not self._require_model():
            return
        self.stop_all()
        try:
            self.camera = Webcam(0).open()
        except CameraError as exc:
            messagebox.showerror("Camera error", str(exc))
            return
        self.btn_capture.configure(state=tk.NORMAL)
        self.btn_stop.configure(state=tk.NORMAL)
        self.v_status.set("Camera live. Click 'Capture & Detect' to analyse a frame.")
        self._camera_step()

    def _camera_step(self) -> None:
        if self.camera is None:
            return
        try:
            self.last_frame = self.camera.read()
        except CameraError as exc:
            self.stop_all()
            messagebox.showerror("Camera error", str(exc))
            return
        self._show(self.view_orig, self.last_frame)
        self.after_id = self.root.after(30, self._camera_step)

    def on_capture(self) -> None:
        if self.last_frame is None or self.detector is None:
            return
        frame = self.last_frame.copy()
        self.stop_all()
        self.source_name = "webcam"
        try:
            self._display(frame, self.detector.predict(frame))
        except Exception as exc:
            messagebox.showerror("Detection error", str(exc))

    # ---------- save / close ----------
    def on_save(self) -> None:
        if self.annotated is None:
            messagebox.showinfo("Nothing to save", "Run a detection first.")
            return
        IMAGES_OUT.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Save annotated image", initialdir=str(IMAGES_OUT),
            initialfile=f"{self.source_name}_{timestamp()}.png", defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if not path:
            return
        try:
            saved = write_image(path, self.annotated)
            self.v_status.set(f"Saved: {saved}")
        except Exception as exc:
            messagebox.showerror("Save error", str(exc))

    def on_close(self) -> None:
        self.stop_all()
        self.root.destroy()


def run() -> None:
    ensure_output_dirs()
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()
