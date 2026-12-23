import cv2
import mediapipe as mp
import os 

#User 
person_name = "Shlok"
save_path = f"dataset/{person_name}"
os.makedirs(save_path, exist_ok = True)

#Mediapipe
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection = 0,min_detection_confidence = 0.7)

#Camera
camera = cv2.VideoCapture(0)
count = 0

print("Press 'c' to capture")
print("Press 'q' to quit")

while True:
    success,frame = camera.read()

    if not success:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)

    if results.detections:
        h, w, _ = frame.shape

        for detection in results.detections:

            bbox = detection.location_data.relative_bounding_box

            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            #Padding
            padding = 40

            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(w, x + bw + padding)
            y2 = min(h, y + bh + padding)

            #Draw Rectangle
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

    cv2.imshow("Capture Faces" ,frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c') and results.detections:
        face = frame[y1:y2, x1:x2]

        count += 1

        filename = os.path.join(save_path , f"{count}.jpg")

        cv2.imwrite(filename, face)
        print(f"Saved: {filename}")

    elif key == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()


