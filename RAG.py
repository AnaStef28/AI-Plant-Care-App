import os
import lancedb
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import LanceDB
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

VECTOR_STORE_PATH = "resources/plant_vector_store"
DATA_SOURCE_PATH = "instructions.txt"
OPENAI_MODEL = "gpt-4o"


def load_data(file_path: str):
    """
    1. Loads the text file.
    2. Chunks the text using RecursiveCharacterTextSplitter.
    3. Creates/Updates the Vector Store.
    """
    print(f"--- Reading data form {file_path} ---")

    loader = TextLoader(file_path, encoding="utf-8")
    raw_docs = loader.load()
    print(f"Loaded.")

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", "!", "?", ";", ":", ",", " "],
        chunk_size=500,
        chunk_overlap=50
    )
    docs = text_splitter.split_documents(raw_docs)
    print(f"Split into {len(docs)} chunks.")

    db = lancedb.connect(VECTOR_STORE_PATH)
    embeddings = OpenAIEmbeddings()

    vector_store = LanceDB.from_documents(
        documents=docs,
        embedding=embeddings,
        connection=db,
        mode="overwrite"
    )

    print("--- Vector ready ---")
    return vector_store


def load_vector_store():
    """
    Loads an existing vector store without re-ingesting data.
    """
    db = lancedb.connect(VECTOR_STORE_PATH)
    embeddings = OpenAIEmbeddings()
    return LanceDB(connection=db, embedding=embeddings)


def retrieve_context(vector_store, query: str, k: int = 3) -> str:
    """
    Embeds the query and performs similarity search to find relevant chunks.
    """

    results = vector_store.similarity_search(query, k=k)

    context_text = '\n\n'.join([doc.page_content for doc in results])
    return context_text


def ask_question(vector_store, user_query: str, provided_context: str = ""):
    """
    Generates response using LLM.
    1. Retrieves chunks from DB (instructions.txt).
    2. Combines with 'provided_context' (Vision data) if available.
    """
    # 1. Retrieval
    db_context = retrieve_context(vector_store, user_query, k=5)

    # 2. Augmentation
    rag_prompt = f"""
    You are a helpful botanical expert assistant. 

    Use the following "Knowledge Base" (General Rules) and "Plant Data" (Specifics) to answer the question.

    --- Knowledge Base (From Text File) ---
    {db_context}

    --- Plant Data (From Vision Analysis) ---
    {provided_context}

    --- User Question ---
    {user_query}

    INSTRUCTIONS:
    1. If the answer is in the "Knowledge Base", use it.
    2. If the answer is in the "Plant Data", use it.
    3. If the information is missing from both, YOU ARE ALLOWED to use your own general knowledge to answer helpfuly.
    """
    #3. Generation
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0.7)
    response = llm.invoke(rag_prompt)

    return response.content