import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import cv2
import drowsiness_detection as dd
import os
import subprocess
import sys

SHAPE_PREDICTOR_PATH = os.path.join(
    os.path.dirname(__file__),
    "shape_predictor_68_face_landmarks.dat"
)

class DrowsinessGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Driver Drowsiness Detection")
        self.root.configure(bg="#f2f2f2")

        # ===== KHỞI TẠO MÔ HÌNH =====
        try:
            dd.init_predictor(SHAPE_PREDICTOR_PATH)
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không load được shape predictor:\n{e}")
            root.destroy()
            return

        self.cap = None
        self.running = False
        self.history_visible = False

        # ===== LAYOUT =====
        self.root.columnconfigure(0, weight=7)
        self.root.columnconfigure(1, weight=2)
        self.root.rowconfigure(0, weight=1)

        # LEFT FRAME
        self.left_frame = tk.Frame(self.root, bg="#f2f2f2")
        self.left_frame.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)

        top_btn_frame = tk.Frame(self.left_frame, bg="#f2f2f2")
        top_btn_frame.pack(fill="x")

        self.out_history_button = tk.Button(
            top_btn_frame, text="Mở lịch sử ngoài",
            command=self.open_history_viewer
        )
        self.out_history_button.pack(pady=(0, 10))

        # VIDEO LABEL
        self.video_label = tk.Label(self.left_frame, bg="#000000")
        self.video_label.pack()

        self.ear_label = tk.Label(
            self.left_frame,
            text="Drowsiness Detection",
            font=("Helvetica", 12),
            bg="#f2f2f2"
        )
        self.ear_label.pack(pady=(10, 5))

        # BUTTONS
        btn_frame = tk.Frame(self.left_frame, bg="#f2f2f2")
        btn_frame.pack(pady=(5, 0))

        self.start_button = tk.Button(
            btn_frame, text="Bắt đầu",
            command=self.start_detection, width=10
        )
        self.start_button.grid(row=0, column=0, padx=5)

        self.stop_button = tk.Button(
            btn_frame, text="Dừng",
            command=self.stop_detection, width=10, state="disabled"
        )
        self.stop_button.grid(row=0, column=1, padx=5)

        self.help_button = tk.Button(
            self.left_frame, text="Hướng dẫn sử dụng",
            command=self.show_help, width=25
        )
        self.help_button.pack(pady=(10, 0))

        # RIGHT FRAME (hidden at start)
        self.history_frame = tk.Frame(self.root, bg="#333333")

        title_label = tk.Label(
            self.history_frame, text="History",
            font=("Helvetica", 16, "bold"),
            bg="#333333", fg="white"
        )
        title_label.pack(anchor="nw", pady=(5, 5), padx=10)

        self.history_text = tk.Text(
            self.history_frame,
            width=30, height=20,
            bg="#333333", fg="#dddddd",
            font=("Consolas", 10),
            state="disabled", borderwidth=0
        )
        self.history_text.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        scroll = tk.Scrollbar(self.history_frame, command=self.history_text.yview)
        self.history_text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")

        self.root.geometry("1200x650")

    # ===== SHOW / HIDE HISTORY PANEL =====
    def show_history_panel(self):
        if not self.history_visible:
            self.history_frame.grid(row=0, column=1, sticky="nsew",
                                    padx=(0, 20), pady=20)
            self.history_visible = True

    def hide_history_panel(self):
        if self.history_visible:
            self.history_frame.grid_remove()
            self.history_visible = False

    # ===== BUTTONS =====
    def start_detection(self):
        if self.running:
            return
        self.running = True
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if hasattr(dd, "reset_state"):
            dd.reset_state()

        self.show_history_panel()
        self.update_video()

    def stop_detection(self):
        self.running = False
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.hide_history_panel()

    def show_help(self):
        msg = (
            "Hướng dẫn sử dụng:\n"
            "- Nhấn 'Bắt đầu' để bật camera và theo dõi.\n"
            "- Nếu phát hiện buồn ngủ / ngáp, hệ thống sẽ cảnh báo.\n"
            "- Lịch sử sự kiện hiển thị ở panel bên phải khi đang chạy.\n"
            "- Nhấn 'Dừng' để tắt camera."
        )
        messagebox.showinfo("Hướng dẫn sử dụng", msg)

    def open_history_viewer(self):
        script_path = os.path.join(os.path.dirname(__file__), "history_viewer.py")
        if not os.path.exists(script_path):
            messagebox.showerror("Lỗi", "Không tìm thấy history_viewer.py")
            return
        subprocess.Popen([sys.executable, script_path])

    # ===============================================================
    # ======================= UPDATE VIDEO ==========================
    # ===============================================================
    def update_video(self):
        if not self.running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.root.after(30, self.update_video)
            return

        try:
            result = dd.process_frame(frame, alarm_func=dd.sound_alarm)
        except Exception as e:
            print("Lỗi trong dd.process_frame:", e)
            self.root.after(30, self.update_video)
            return

        if not isinstance(result, (list, tuple)) or len(result) < 5:
            print("process_frame trả về không đúng định dạng:", result)
            self.root.after(30, self.update_video)
            return

        # Lấy đúng 5 biến cần thiết
        frame, EAR, MAR, drowsy, yawn_flag, *rest = result

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)

        self.video_label.imgtk = imgtk
        self.video_label.config(image=imgtk)

        try:
            self.ear_label.config(text=f"EAR: {EAR:.2f}   MAR: {MAR:.2f}")
        except:
            self.ear_label.config(text=f"EAR: {EAR}   MAR: {MAR}")

        if self.history_visible and hasattr(dd, "get_history"):
            self.update_history_panel()

        self.root.after(30, self.update_video)

    # ===============================================================
    def update_history_panel(self):
        logs = dd.get_history(max_items=20) if hasattr(dd, "get_history") else []

        self.history_text.config(state="normal")
        self.history_text.delete("1.0", tk.END)

        for line in logs:
            self.history_text.insert(tk.END, line + "\n")

        self.history_text.config(state="disabled")
        self.history_text.see(tk.END)


if __name__ == "__main__":
    root = tk.Tk()
    app = DrowsinessGUI(root)
    root.mainloop()
