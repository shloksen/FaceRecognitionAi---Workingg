import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis


# Load InsightFace

app = FaceAnalysis(name="buffalo_sc")
app.prepare(ctx_id=-1, det_size=(320, 320))


# Load Embeddings

with open("embeddings/face_embedding.pkl", "rb") as f:
    data = pickle.load(f)

known_embeddings = data["embeddings"]
known_names = data["names"]

# Normalize all known embeddings
known_embeddings = known_embeddings / np.linalg.norm(
    known_embeddings,
    axis=1,
    keepdims=True
)


# Camera

camera = cv2.VideoCapture(0)

print("Press Q to quit")

while True:

    success, frame = camera.read()

    if not success:
        break

    faces = app.get(frame)

    for face in faces:

        x1, y1, x2, y2 = face.bbox.astype(int)

        embedding = face.embedding.astype(np.float32)

        # Normalize current embedding
        embedding = embedding / np.linalg.norm(embedding)

        # Cosine Similarity
        similarities = np.dot(known_embeddings, embedding)

        best_match = np.argmax(similarities)
        best_score = similarities[best_match]

        print("Similarity :", best_score)

        if best_score > 0.45:
            name = known_names[best_match]
            color = (0, 255, 0)
        else:
            name = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            frame,
            f"{name}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Score: {best_score:.2f}",
            (x1, y2 + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()