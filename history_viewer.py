# history_viewer.py
import tkinter as tk
import os

LOG_FILE = os.path.join(os.path.dirname(__file__), "history_log.txt")

def refresh_history():
    text_widget.config(state="normal")
    text_widget.delete("1.0", tk.END)

    if not os.path.exists(LOG_FILE):
        text_widget.insert(tk.END, "Chưa có file history_log.txt.\n")
    else:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content == "":
                text_widget.insert(tk.END, "Chưa có lịch sử.\n")
            else:
                text_widget.insert(tk.END, content)

    text_widget.config(state="disabled")
    root.after(1000, refresh_history)   # refresh mỗi giây

root = tk.Tk()
root.title("Lịch sử sự kiện")

text_widget = tk.Text(root, width=60, height=30, bg="#222222",
                      fg="#00ff99", font=("Consolas", 11),
                      borderwidth=0, state="disabled")

text_widget.pack(fill="both", expand=True)

refresh_history()
root.mainloop()
