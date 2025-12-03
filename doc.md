# Plant Care AI

A full-stack AI application that identifies plants from images and provides detailed, context-aware care guides using Retrieval Augmented Generation (RAG).

## Overview

Plant Care AI combines Computer Vision with Generative AI to act as a personal botanical expert.

1. **Vision:** Uses a custom VGG11 model to classify plant species from photos.

2. **RAG:** Consults a curated knowledge base (`instructions.txt`) to provide accurate care advice.

3. **LLM:** Synthesizes structured data and specific care instructions into a user-friendly format.

## Project structure

### Backend 

* **main.py**: The FastAPI server. Handles API requests, coordinates the AI models, and serves endpoints.

* **RAG.py**: Manages the Vector Database (LanceDB). Handles text chunking, embedding generation (OpenAI), and context retrieval.

* **classifier.py**: Loads the PyTorch model (`best-vgg11-model.ckpt`) and performs image inference.

* **LLM.py**: Interacts with OpenAI to generate structured plant facts (The "Plant Care Card").

* **PlantCareCard.py**: Pydantic data model defining the schema for plant statistics (water, soil, light, etc.).

### Frontend 

* **frontend.py**: A Streamlit web interface. Provides a clean UI for image uploading and chatting with the bot.

### Data and resources

* **instructions.txt**: The raw text knowledge base containing expert care guides.

* **best-vgg11-model.ckpt**: The trained PyTorch model weights for plant classification.

* **resources/**: (Auto-generated) Stores the LanceDB vector database.

### Docker

* **docker-compose.yml**: Manages the frontend and backend containers.

* **Dockerfile.backend**: Container configuration for the FastAPI API.

* **Dockerfile.frontend**: Container configuration for the Streamlit UI.

## Installation and usage

### Prerequisites

* Docker & Docker Compose

* An OpenAI API Key

### How to run with docker 

1. **Set your API Key**
2. **Build and run:** docker-compose up --build
3. **Access the app:** open 

## API Endpoints

### POST /analyze

Input: A plant image file (UploadFile).
Process:

* Classifies the image using classifier.py.

* Generates structured stats using LLM.py.

* Retrieves care guides from the vector store using RAG.py.

Output: JSON containing the detected name, a care_card object, and a written care_guide.

### POST /ask

Input: JSON {"question": "..."}.

Process: Performs a similarity search in the vector DB and uses the LLM to answer user questions based on instructions.txt.

Output: JSON {"answer": "..."}.

## Model Details

* Vision Model: VGG11 (PyTorch Lightning) trained on the yudhaislamisulistya/plants-type-datasets dataset from kaggle.

* Embeddings: OpenAI text-embedding-3-small (via LangChain).

* Vector DB: LanceDB (Local, serverless vector storage).

* LLM: GPT-4o.