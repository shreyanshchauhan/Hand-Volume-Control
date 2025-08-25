import cv2
import mediapipe as mp
import pyautogui

webcam = cv2.VideoCapture(0)
my_hands = mp.solutions.hands.Hands()
drawing_utils = mp.solutions.drawing_utils

x1, x2, y1, y2 = 0, 0, 0, 0

while True:
    _, image = webcam.read()
    image = cv2.flip(image, 1)
    frame_height, frame_width, _ = image.shape
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    output = my_hands.process(rgb_image)
    hands = output.multi_hand_landmarks
    if hands:
        for hand in hands:
            drawing_utils.draw_landmarks(image, hand)
            landmarks = hand.landmark
            for id, landmark in enumerate(landmarks):
                x = int(landmark.x * frame_width)
                y = int(landmark.y * frame_height)
                if id == 8:
                    cv2.circle(img=image, center=(x, y), radius=8, thickness=3, color=(0, 0, 255))
                    x1 = x
                    y1 = y
                if id == 4:
                    cv2.circle(img=image, center=(x, y), radius=8, thickness=3, color=(255, 0, 0))
                    x2 = x
                    y2 = y
        dist = ((x1-x2)**2 + (y1-y2)**2)**0.5//4
        cv2.line(img=image, pt1=(x1, y1), pt2=(x2, y2), color=(0,255,0), thickness=2)
        if dist > 50:
            pyautogui.press('volumeup')
        else:
            pyautogui.press('volumedown')
    cv2.imshow("Hand Gesture Recognition", image)
    key = cv2.waitKey(1)
    if key == 27:
        break
webcam.release()
cv2.destroyAllWindows()