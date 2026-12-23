import os
import cv2
import pickle 
import numpy as np 
from insightface.app import FaceAnalysis

#InsightFace
app = FaceAnalysis(name="buffalo_sc")
app.prepare(ctx_id= -1, det_size=(320,320))

#Paths
DATASET_PATH = "dataset"
EMBEDDING_FILE = "embeddings/face_embedding.pkl"

embeddings =[]
names = []

#Read Dataset

for person in os.listdir(DATASET_PATH):
    person_folder = os.path.join(DATASET_PATH,person)

    if not os.path.isdir(person_folder):
        continue

    print(f"/nProcessing{person}...")

    for image_name in os.listdir(person_folder):
        image_path = os.path.join(person_folder,image_name)
        image = cv2.imread(image_path)

        if image is None:
            continue

        faces = app.get(image)
        print(f"{image_name} -> Faces Found: {len(faces)}")

        if len(faces) == 0 :
            continue

        #Largest Face
        face = max(faces, key = lambda x:(x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))

        embedding = face.embedding.astype(np.float32)

        #Normalize
        embedding= embedding / np.linalg.norm(embedding)

        embeddings.append(embedding)
        names.append(person)

#save 
embeddings = np.array(embeddings, dtype= np.float32)

print("\n======================")
print("Total Faces Encoded :" , len(embeddings))
print("Embedding Shape :", embeddings.shape)
print("========================")

os.makedirs("embeddings" , exist_ok=True)

with open(EMBEDDING_FILE, "wb") as f:

    pickle.dump(
        {
            "embeddings":embeddings,
            "names": names
        },
        f
    )

print("\nEmbeddings Saved Succesfully.")
