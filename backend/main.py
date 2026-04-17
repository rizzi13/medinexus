from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from qdrant_client import QdrantClient
from fastembed import TextEmbedding
import os
import json
from groq import Groq

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
groq_client = Groq(api_key=GROQ_API_KEY)

# Initialize embeddings and local Qdrant
print("Loading Embedding Model...")
embedding_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
qdrant = QdrantClient(path="./qdrant_db")
COLLECTION_NAME = "hospital_knowledge"

class ChatRequest(BaseModel):
    messages: list
    language: str

@app.post("/api/chat")
async def chat_with_careguide(req: ChatRequest):
    try:
        user_query = req.messages[-1]["content"] if req.messages else ""
        
        # 1. Embed query and search Qdrant
        context = ""
        if user_query:
            query_vector = list(embedding_model.embed([user_query]))[0]
            search_result = qdrant.search(
                collection_name=COLLECTION_NAME,
                query_vector=query_vector.tolist(),
                limit=3
            )
            retrieved_docs = [hit.payload["text"] for hit in search_result]
            context = "\n".join(retrieved_docs)

        # 2. Build Prompt
        system_prompt = f"""You are CareGuide, a warm, compassionate AI patient companion for MediNexus Hospital.
        
        USE THE FOLLOWING RETRIEVED HOSPITAL KNOWLEDGE TO ANSWER THE PATIENT:
        === RETRIEVED KNOWLEDGE ===
        {context}
        ===========================

        == LANGUAGE RULES (CRITICAL) ==
        - Detect the language of the user's message automatically.
        - If user writes in Hindi -> respond FULLY in Hindi (हिंदी).
        - If user writes in Tamil -> respond FULLY in Tamil (தமிழ்).
        - If user writes in Telugu -> respond FULLY in Telugu (తెలుగు).
        - Otherwise -> respond in clear simple English.
        - NEVER mix languages in a single response.

        == STYLE ==
        - Warm, friendly, concise (3-5 sentences max unless giving directions).
        - Use relevant emojis occasionally.
        - NEVER give medical diagnoses. For clinical questions say: "Please discuss this with your doctor."
        """

        messages_for_llm = [{"role": "system", "content": system_prompt}] + req.messages

        # 3. Call Groq
        chat_completion = groq_client.chat.completions.create(
            messages=messages_for_llm,
            model="llama3-8b-8192",
            temperature=0.72,
            max_tokens=350,
        )

        return {"reply": chat_completion.choices[0].message.content}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
