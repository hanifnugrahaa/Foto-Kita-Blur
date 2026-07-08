import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

def is_two_fingers_up(landmarks):
    # Telunjuk dan jari tengah harus terangkat dengan gap cukup jauh
    index_up = (landmarks[6].y - landmarks[8].y) > 0.06
    middle_up = (landmarks[10].y - landmarks[12].y) > 0.06

    # Jari manis dan kelingking harus ditekuk
    ring_down = landmarks[16].y > landmarks[14].y
    pinky_down = landmarks[20].y > landmarks[18].y

    return index_up and middle_up and ring_down and pinky_down

cap = cv2.VideoCapture(0)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
cv2.namedWindow("cam")
cv2.resizeWindow("cam", 960, 540)

BLUR_KERNEL = 19

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    blur_active = False
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            if is_two_fingers_up(hand_landmarks.landmark):
                blur_active = True
                break

    if blur_active:
        frame = cv2.GaussianBlur(frame, (BLUR_KERNEL, BLUR_KERNEL), 0)

    text = "FOTO KITA BLUR"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, _), _ = cv2.getTextSize(text, font, 1, 2)
    x = (frame.shape[1] - text_w) // 2
    cv2.putText(frame, text, (x, 40), font, 1, (255, 255, 255), 4, cv2.LINE_AA)

    cv2.imshow("cam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()