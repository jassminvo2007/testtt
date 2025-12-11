from scipy.spatial import distance as dist
import playsound
import cv2


def calculate_EAR(eye):
    """Calculate the EAR (eye aspect ratio)."""
    distances_p1_p5 = dist.euclidean(eye[1], eye[5])
    distance_p2_p4 = dist.euclidean(eye[2], eye[4])
    distance_p0_p3 = dist.euclidean(eye[0], eye[3])

    EAR = (distances_p1_p5 + distance_p2_p4) / (2 * distance_p0_p3)
    return EAR


def sound_alarm(path_alarm):
    """Play an alarm sound."""
    playsound.playsound(path_alarm)


def draw_contours(image, cnt):
    """
    TẮT VẼ VIỀN MẮT:
    Hàm này giờ không vẽ gì nữa, chỉ trả về image gốc.
    """
    # hull = cv2.convexHull(cnt)
    # cv2.drawContours(image, [hull], -1, (0, 255, 0), 1)
    return image
