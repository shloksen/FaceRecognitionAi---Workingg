import cv2 
import mediapipe as mp 

#MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=0,min_detection_confidence=0.5)

#Drawing utility
mp_drawing = mp.solutions.drawing_utils

camera = cv2.VideoCapture(0)

while True:
    success, frame = camera.read()

    if not success:
        break

    # convert BGR to RGB
    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

    #Detect face
    results = face_detection.process(rgb)

    # Draw Detections
    if results.detections:
        for detection in results.detections:
            mp_drawing.draw_detection(frame,detection)

        cv2.imshow("Face Recognition Ai", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


camera.release()
cv2.destroyAllWindows()
