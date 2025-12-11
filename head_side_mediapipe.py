# head_side_mediapipe.py
import cv2
import numpy as np
import mediapipe as mp
import time

class HeadPoseEstimator:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        # Khởi tạo model 1 lần duy nhất để tối ưu tốc độ
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1, 
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Cấu hình thời gian
        self.LOOK_SIDE_THRESHOLD = 1.5  # Giây
        self.look_start_time = None
        self.current_state = "OK" # OK, LOOKING LEFT, LOOKING RIGHT

    def process(self, frame):
        """
        Nhận frame, trả về (state, text_to_display)
        state: "OK", "LEFT", "RIGHT"
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        direction = "OK"

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            
            # Logic cũ của bạn: so sánh số lượng điểm bên trái/phải tâm
            # Lưu ý: Mediapipe landmark x, y là normalized (0.0 -> 1.0)
            
            # Lấy 2 điểm mắt để làm mốc đơn giản hoặc dùng logic đếm điểm như cũ
            # Để giữ nguyên logic của bạn:
            lm_points = np.array([(lm.x * w, lm.y * h) for lm in landmarks])
            
            # Điểm 33 (mắt trái trong), 263 (mắt phải trong) làm trục giữa
            center_x = (landmarks[33].x * w + landmarks[263].x * w) / 2
            
            # Đếm số điểm nằm bên trái và bên phải trục giữa của mặt
            left_count = np.sum(lm_points[:, 0] < center_x)
            right_count = np.sum(lm_points[:, 0] > center_x)

            # Logic xác định hướng
            if left_count < 0.8 * right_count:
                direction = "RIGHT" # Nhìn phải (theo hướng người xem là quay phải)
            elif right_count < 0.8 * left_count:
                direction = "LEFT"  # Nhìn trái
            else:
                direction = "OK"

        # Xử lý thời gian (Timer)
        if direction != "OK":
            if self.current_state != direction:
                # Bắt đầu đếm giờ nếu chuyển trạng thái mới
                self.current_state = direction
                self.look_start_time = time.time()
            
            # Kiểm tra xem đã nhìn quá lâu chưa
            if self.look_start_time is not None:
                elapsed = time.time() - self.look_start_time
                if elapsed > self.LOOK_SIDE_THRESHOLD:
                    return f"LOOKING {direction}"
        else:
            # Reset nếu nhìn thẳng
            self.current_state = "OK"
            self.look_start_time = None

        return "OK"