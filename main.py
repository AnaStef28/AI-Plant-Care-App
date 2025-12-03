from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from pydantic import BaseModel
import os

from LLM import get_plant_care_plan
from PlantCareCard import PlantCareCard
from classifier import load_model, predict_single_image

import RAG

app = FastAPI(title="Plant Care AI")

MODEL_PATH = "best-vgg11-model.ckpt"
vision_model = None
vector_store = None

class QuestionRequest(BaseModel):
    question: str

class AnalyzeRequest(BaseModel):
    detected_plant:str
    care_card: PlantCareCard
    care_guide: str

@app.on_event("startup")
def startup_event():
    global vision_model, vector_store

    if os.path.exists(MODEL_PATH):
        vision_model = load_model(MODEL_PATH)
        print("Vision model loaded.")
    else:
        print(f"WARNING: Model file '{MODEL_PATH}' not found. Vision features will fail.")

    if os.path.exists(RAG.VECTOR_STORE_PATH):
        try:
            vector_store = RAG.load_vector_store()
            print("RAG Vector Store loaded.")
        except Exception as e:
            print(f"Failed to load vector store: {e}")
    elif os.path.exists(RAG.DATA_SOURCE_PATH):
        print("Vector store missing. Creating from instructions.txt...")
        vector_store = RAG.load_data(RAG.DATA_SOURCE_PATH)
    else:
        print("WARNING: No RAG data found.")


@app.get("/")
def home():
    return {"message": "Use /analyze to identify plants or /ask to chat with the expert."}


@app.post("/analyze", response_model=AnalyzeRequest)
async def analyze_plant(file: UploadFile = File(...)):
    global vision_model

    if vision_model is None:
        raise HTTPException(status_code=500, detail="Vision model not loaded on server.")

    # read image
    image_bytes = await file.read()

    # classify
    try:
        detected_plant = predict_single_image(vision_model, image_bytes)
        print(f"--- [Vision]: Detected {detected_plant} ---")
    except Exception as e:
        print(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail="Image processing failed.")

    # call LLM + RAG
    care_card = get_plant_care_plan(detected_plant)

    global vector_store

    if not vector_store:
        raise HTTPException(status_code=503, detail="RAG Knowledge Base is unavailable.")

    rag_prompt = (
        f"I have identified a {detected_plant}. "
        f"Here are the care details: {care_card.dict()}. "
        f"Using these details, write a friendly, cohesive care guide paragraph."
    )

    try:
        answer = RAG.ask_question(vector_store, rag_prompt)

        return {
            "detected_plant": detected_plant,
            "care_card": care_card,
            "care_guide": answer
        }
    except Exception as e:
        print(f"RAG Error: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate answer.")


@app.post("/ask")
async def ask_expert(request: QuestionRequest):
    """
    Ask a specific question to the RAG agent.
    """
    global vector_store

    if not vector_store:
        raise HTTPException(status_code=503, detail="RAG Knowledge Base is unavailable.")

    try:
        answer = RAG.ask_question(vector_store, request.question)
        return {"answer": answer}
    except Exception as e:
        print(f"RAG Error: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate answer.")