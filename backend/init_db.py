from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from fastembed import TextEmbedding
import uuid

# Data to populate
HOSPITAL_KNOWLEDGE = [
    "Hospital Layout - Ground Floor: Emergency, Pharmacy, Canteen, Restrooms.",
    "Hospital Layout - 1st Floor: Blood Bank (Wing B), Laboratory, General Wards (G-01 to G-07).",
    "Hospital Layout - 2nd Floor: Radiology / X-Ray (Wing A), Cardiac Ward (C-01, C-02).",
    "Hospital Layout - 3rd Floor: ICU (Beds 1-4), Physiotherapy / Rehab Centre.",
    "Patient 'Rajesh' Appointments today: 10:30 -> Dr. Patel, Cardiology, Room 205 [COMPLETED]. 14:00 -> Blood Test, 1st Floor Lab [UPCOMING]. 16:30 -> Physiotherapy, Ground Floor [SCHEDULED].",
    "Patient 'Rajesh' Medications: Metformin 500mg (after breakfast 8:00), Amlodipine 5mg (after lunch 13:00), Aspirin 75mg (after dinner 20:00). Next dose: 14:30.",
    "Today's Menu: Breakfast - Idli, Sambar, Chutney | Lunch - Rice, Dal, Vegetables (low-sodium/diabetic diet) | Dinner - Roti, Paneer Curry.",
    "Nurse Call emergency protocol: If a patient requests a nurse or says 'help', press the bedside button or CareGuide will notify the floor nurse immediately.",
    "Visiting Hours: 16:00 to 19:00 daily. Max 2 visitors per patient."
]

print("Loading embedding model...")
embedding_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

print("Initializing local Qdrant...")
qdrant = QdrantClient(path="./qdrant_db")

COLLECTION_NAME = "hospital_knowledge"

# Create collection
if qdrant.collection_exists(COLLECTION_NAME):
    qdrant.delete_collection(COLLECTION_NAME)

qdrant.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

print("Embedding and indexing data...")
embeddings = list(embedding_model.embed(HOSPITAL_KNOWLEDGE))

points = []
for i, text in enumerate(HOSPITAL_KNOWLEDGE):
    points.append(
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embeddings[i].tolist(),
            payload={"text": text}
        )
    )

qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
print(f"Successfully indexed {len(points)} documents into Qdrant Local!")
