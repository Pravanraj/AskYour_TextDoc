import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from langchain.document_loaders import TextLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.llms import CTransformers

# ---------- Configuration ----------
MODEL_PATH = "/Users/dhinakar/Downloads/College/Project/rag/Mistral 7B Instruct v0.1.gguf"
DATA_PATH = "speech.txt"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---------- FastAPI Setup ----------
app = FastAPI()

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str

# ---------- Load Model and RAG Chain at Startup ----------
def load_llm():
    return CTransformers(
        model="/Users/dhinakar/Downloads/College/Project/rag/Mistral 7B Instruct v0.1.gguf",
        model_type="mistral",
        config={"max_new_tokens": 256, "temperature": 0.5}
    )

def load_chunks():
    loader = TextLoader(DATA_PATH, encoding="utf-8")
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    return chunks

def get_vector_store(_chunks):
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return FAISS.from_documents(_chunks, embeddings)

def get_rag_chain():
    chunks = load_chunks()
    vectordb = get_vector_store(chunks)
    retriever = vectordb.as_retriever()
    llm = load_llm()
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=False
    )
    return chain

rag_chain = get_rag_chain()

# ---------- API Endpoint ----------
@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    try:
        answer = rag_chain.run(request.question)
        return QueryResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
