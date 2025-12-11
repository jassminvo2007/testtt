# drowsiness_detection.py
import imutils
from imutils import face_utils
import dlib
import cv2
import numpy as np
import datetime
from threading import Thread
import os # Thêm os để check file tồn tại

from hammiu import calculate_EAR, sound_alarm
from hammiu import config
from remove_contours import remove_colored_contours

# === IMPORT MODULE MỚI ===
from head_side_mediapipe import HeadPoseEstimator 

# ================== HÀM TÍNH MAR ==================
def mouth_aspect_ratio(mouth):
    def dist(a, b):
        return np.linalg.norm(a - b)

    A = dist(mouth[13], mouth[19])
    B = dist(mouth[14], mouth[18])
    C = dist(mouth[15], mouth[17])
    D = dist(mouth[12], mouth[16]) + 1e-6
    return float((A + B + C) / (2.0 * D))

# ================== BIẾN TRẠNG THÁI ==================
total = 0
total_yawn = 0
alarm_on = False

YAWN_MAR_THRESHOLD = 0.4
YAWN_CONSEC_FRAMES = 15

history = []
MAX_HISTORY = 5

prev_drowsy = False
prev_yawn_flag = False
prev_distracted = False # Biến mới để check trạng thái quay đầu

LOG_FILE = "history_log.txt"
ALARM_SOUND = "preview.mp3"

detector = None
predictor = None
head_pose_estimator = None # Biến global cho HeadPose

# LANDMARK IDX
(left_start, left_end)   = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(right_start, right_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mouth_start, mouth_end) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

def get_history(max_items=5):
    if max_items is None:
        return history[:]
    return history[-max_items:]

def cleanup_old_logs(days=1):
    try:
        if not os.path.exists(LOG_FILE):
            return
        cutoff = datetime.datetime.now() - datetime.timedelta(days=days)
        new_lines = []
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s: continue
                ts_str = s[:19]
                try:
                    ts = datetime.datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    new_lines.append(line)
                    continue
                if ts >= cutoff:
                    new_lines.append(line)
        with open(LOG_FILE, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
    except Exception as e:
        print(f"[LOG CLEANUP ERROR] {e}")

def write_log(text):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")
    cleanup_old_logs(days=1)

# ================== HÀM INIT CẬP NHẬT ==================
def init_predictor(shape_predictor_path: str):
    """
    Khởi tạo detector, predictor (Dlib) VÀ HeadPoseEstimator (MediaPipe)
    """
    global detector, predictor, head_pose_estimator
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(shape_predictor_path)
    
    # Khởi tạo module quay đầu
    print("[INFO] Loading MediaPipe FaceMesh...")
    head_pose_estimator = HeadPoseEstimator()

def set_alarm_sound(path: str):
    global ALARM_SOUND
    ALARM_SOUND = path

def process_frame(frame, alarm_func=None):
    """
    Xử lý 1 frame: EAR, MAR, Head Pose
    """
    global total, total_yawn, alarm_on
    global history, prev_drowsy, prev_yawn_flag, prev_distracted
    global detector, predictor, head_pose_estimator

    if detector is None or head_pose_estimator is None:
        raise RuntimeError("Chưa gọi init_predictor()!")

    # 1. Xử lý Head Pose (MediaPipe) trước
    # MediaPipe cần RGB, Dlib cần Gray hoặc RGB
    head_status = head_pose_estimator.process(frame) # Trả về "OK", "LOOKING LEFT", "LOOKING RIGHT"
    
    is_distracted = (head_status != "OK")

    if is_distracted:
        cv2.putText(frame, f"DISTRACTED: {head_status}", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    # 2. Xử lý Dlib (Mắt/Miệng)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 1) # Dlib detector hơi nặng

    drowsy = False
    yawn_flag = False
    EAR = 0.0
    MAR = 0.0

    # Nếu Dlib không bắt được mặt (do quay đi quá nhiều), ta chỉ dựa vào is_distracted
    if len(rects) == 0 and is_distracted:
        # Không thấy mặt + đang quay đầu => Cảnh báo luôn
        pass 

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        # EAR
        left_eye  = shape[left_start:left_end]
        right_eye = shape[right_start:right_end]
        left_EAR  = calculate_EAR(left_eye)
        right_EAR = calculate_EAR(right_eye)
        EAR = (left_EAR + right_EAR) / 2.0

        cv2.putText(frame, f"EAR: {EAR:.2f}", (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)

        # MAR
        mouth = shape[mouth_start:mouth_end]
        MAR = mouth_aspect_ratio(mouth)
        cv2.putText(frame, f"MAR: {MAR:.2f}", (300, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 1)

        # LOGIC EAR
        if EAR > config.EAR_THRESHOLD:
            total = 0
            cv2.putText(frame, "Eyes open", (2, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)
        else:
            total += 1

        # LOGIC MAR
        if MAR > YAWN_MAR_THRESHOLD:
            total_yawn += 1
        else:
            total_yawn = 0

        if total_yawn > YAWN_CONSEC_FRAMES:
            yawn_flag = True
            cv2.putText(frame, "Yawn detected", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        if total > config.EAR_CONSEC_FRAMES:
            drowsy = True
        
        if yawn_flag:
            drowsy = True
        
        break # Chỉ xử lý 1 mặt

    # ===== CẢNH BÁO CHUNG =====
    # Kích hoạt báo động nếu: Buồn ngủ HOẶC Mất tập trung (quay đầu)
    trigger_alarm = drowsy or is_distracted

    if drowsy:
        cv2.putText(frame, "Drowsiness detect", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    if trigger_alarm:
        if not alarm_on and alarm_func is not None:
            alarm_on = True
            t = Thread(target=alarm_func, args=(ALARM_SOUND,))
            t.daemon = True
            t.start()
    else:
        alarm_on = False

    # ===== GHI LOG / HISTORY =====
    now_dt = datetime.datetime.now()
    now = now_dt.strftime("%Y-%m-%d %H:%M:%S")

    # Log Ngáp
    if yawn_flag and not prev_yawn_flag:
        msg = f"{now} - Yawn detected"
        history.append(msg)
        write_log(msg)

    # Log Buồn ngủ
    if drowsy and not prev_drowsy:
        msg = f"{now} - Drowsiness detected"
        history.append(msg)
        write_log(msg)
        
    # Log Quay đầu (Mới)
    if is_distracted and not prev_distracted:
        msg = f"{now} - Distraction: {head_status}"
        history.append(msg)
        write_log(msg)

    if len(history) > 50:
        history = history[-50:]

    # Cập nhật trạng thái cũ
    prev_yawn_flag = yawn_flag
    prev_drowsy = drowsy
    prev_distracted = is_distracted

    frame = remove_colored_contours(frame)
    # Trả về thêm biến is_distracted nếu GUI cần dùng
    return frame, EAR, MAR, drowsy, yawn_flag, is_distracted

# ================== PHẦN MAIN (CLI) ==================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--shape_predictor", required=True)
    parser.add_argument("-a", "--alarm", required=True)
    parser.add_argument("-w", "--webcam", type=int, default=0)
    args = vars(parser.parse_args())

    init_predictor(args["shape_predictor"])
    set_alarm_sound(args["alarm"])

    video = cv2.VideoCapture(args["webcam"])
    # Giảm độ phân giải để chạy mượt hơn khi gộp 2 model
    video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Nhấn Q để thoát...")
    
    while True:
        ret, frame = video.read()
        if not ret: break

        # Hàm process_frame giờ trả về 6 giá trị
        frame, EAR, MAR, drowsy, yawn_flag, dist = process_frame(frame, alarm_func=sound_alarm)

        # Vẽ History panel (giữ nguyên logic cũ)
        h, w = frame.shape[:2]
        side_w = int(w * 0.25)
        history_panel = np.zeros((h, side_w, 3), dtype=np.uint8)
        history_panel[:] = (40, 40, 40)
        
        cv2.putText(history_panel, "History", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        y = 60
        for msg in reversed(history[-MAX_HISTORY:]):
            cv2.putText(history_panel, msg[:24], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            y += 20
            
        combined = np.hstack([frame, history_panel])
        cv2.imshow("Output", combined)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video.release()
    cv2.destroyAllWindows()