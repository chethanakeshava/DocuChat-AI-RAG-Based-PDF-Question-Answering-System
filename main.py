"""
RAG Chatbot — FastAPI + LangChain + FAISS + Gemini API
Author: Chethana Keshava Shettigar
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import os
import shutil
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

app = FastAPI(
    title="RAG Chatbot API",
    description="Retrieval-Augmented Generation chatbot using LangChain, FAISS, and Gemini API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global vector store
vectorstore = None
qa_chain    = None

UPLOAD_DIR = "uploaded_pdfs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Request / Response models ──────────────────────────────
class QuestionRequest(BaseModel):
    question: str

class AnswerResponse(BaseModel):
    question: str
    answer:   str
    source_pages: list[int]

class StatusResponse(BaseModel):
    status:  str
    message: str

# ── Prompt template ────────────────────────────────────────
PROMPT_TEMPLATE = """
You are a helpful AI assistant. Use the following context retrieved from
the uploaded document to answer the user's question accurately and concisely.

If the answer is not found in the context, say:
"I could not find relevant information in the uploaded document."

Context:
{context}

Question: {question}

Answer:
"""

# ── Helper: build RAG chain ────────────────────────────────
def build_rag_chain(pdf_path: str):
    global vectorstore, qa_chain

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file")

    # 1. Load PDF
    loader    = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages from PDF")

    # 2. Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size    = 1000,
        chunk_overlap = 200,
        separators    = ["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    # 3. Create embeddings + FAISS vector store
    embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=api_key
)
    
    
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local("faiss_index")
    print("FAISS vector store created and saved")

    # 4. Build LLM
    llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0.3,
    max_tokens=1024
)

    # 5. Build prompt
    prompt = PromptTemplate(
        template        = PROMPT_TEMPLATE,
        input_variables = ["context", "question"]
    )

    # 6. Build RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm                     = llm,
        chain_type              = "stuff",
        retriever               = vectorstore.as_retriever(
                                    search_type   = "similarity",
                                    search_kwargs = {"k": 4}
                                  ),
        return_source_documents = True,
        chain_type_kwargs       = {"prompt": prompt}
    )
    print("RAG chain ready")
    return True


# ── Routes ─────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def root():
    """Serve the chat UI"""
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
def health():
    return {
        "status"            : "running",
        "vectorstore_ready" : vectorstore is not None,
        "chain_ready"       : qa_chain is not None
    }


@app.post("/upload", response_model=StatusResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF and build the RAG index"""

    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400,
                            detail="Only PDF files are supported.")

    pdf_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(pdf_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        build_rag_chain(pdf_path)
        return StatusResponse(
            status  = "success",
            message = f"PDF '{file.filename}' processed successfully. "
                      f"You can now ask questions."
        )
    except Exception as e:
        raise HTTPException(status_code=500,
                            detail=f"Error processing PDF: {str(e)}")


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    """Ask a question against the uploaded PDF"""

    if qa_chain is None:
        raise HTTPException(
            status_code=400,
            detail="No PDF uploaded yet. Please upload a PDF first via /upload"
        )

    if not request.question.strip():
        raise HTTPException(status_code=400,
                            detail="Question cannot be empty.")

    try:
        result = qa_chain.invoke({"query": request.question})
        answer      = result["result"]
        source_docs = result.get("source_documents", [])
        source_pages = list(set(
            doc.metadata.get("page", 0) + 1
            for doc in source_docs
        ))

        return AnswerResponse(
            question     = request.question,
            answer       = answer,
            source_pages = sorted(source_pages)
        )

    except Exception as e:
        raise HTTPException(status_code=500,
                            detail=f"Error generating answer: {str(e)}")


@app.delete("/reset", response_model=StatusResponse)
def reset():
    """Clear the current vector store and chain"""
    global vectorstore, qa_chain
    vectorstore = None
    qa_chain    = None

    if os.path.exists("faiss_index"):
        shutil.rmtree("faiss_index")

    return StatusResponse(
        status  = "success",
        message = "Vector store cleared. Upload a new PDF to start again."
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)