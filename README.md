# RAG Chatbot — LangChain + FAISS + Gemini + FastAPI
 
> Upload any PDF and chat with it using Retrieval-Augmented Generation (RAG).
> Built with LangChain, FAISS vector database, Google Gemini API, and FastAPI.
 
---
 
## What it does
 
1. **Upload a PDF** — any document (research paper, manual, report, book chapter)
2. **Auto-indexing** — the PDF is split into chunks and embedded into a FAISS vector store
3. **Ask questions** — type any question about the document
4. **Gemini answers** — retrieves the most relevant chunks and generates a grounded answer
5. **Source pages** — every answer shows which pages the context came from
---
 
## Architecture
 
```
User uploads PDF
      ↓
PyPDFLoader → loads all pages
      ↓
RecursiveCharacterTextSplitter → splits into 1000-char chunks (200 overlap)
      ↓
GoogleGenerativeAIEmbeddings → embeds each chunk (models/embedding-001)
      ↓
FAISS VectorStore → stores + indexes all embeddings locally
      ↓
User asks question
      ↓
FAISS similarity search → retrieves top 4 relevant chunks
      ↓
RetrievalQA chain → sends context + question to Gemini 1.5 Flash
      ↓
Gemini generates answer → returned with source page numbers
```
 
---
 
## Tech Stack
 
| Layer | Technology |
|---|---|
| LLM | Google Gemini 1.5 Flash |
| Embeddings | Google Generative AI Embeddings (embedding-001) |
| Vector DB | FAISS (Facebook AI Similarity Search) |
| Orchestration | LangChain (RetrievalQA chain) |
| Backend API | FastAPI + Uvicorn |
| PDF Parsing | PyPDF |
| Frontend | Vanilla HTML/CSS/JavaScript |
| Config | python-dotenv |
 
---
 
## Project Structure
 
```
rag-chatbot/
├── main.py              ← FastAPI app + RAG pipeline
├── static/
│   └── index.html       ← Chat UI
├── requirements.txt
├── .env.example         ← API key template
├── .gitignore
└── README.md
```
 
---
 
## Setup & Run
 
### 1. Clone the repo
```bash
git clone https://github.com/chethanakeshava/rag-chatbot.git
cd rag-chatbot
```
 
### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux
```
 
### 3. Install dependencies
```bash
pip install -r requirements.txt
```
 
### 4. Add your Gemini API key
```bash
# Copy the example file
cp .env.example .env
 
# Open .env and replace with your real key
# Get key from: https://aistudio.google.com/app/apikey
GEMINI_API_KEY=your_actual_key_here
```
 
### 5. Run the app
```bash
uvicorn main:app --reload
```
 
### 6. Open in browser
```
http://localhost:8000
```
 
---
 
## API Endpoints
 
| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Chat UI |
| GET | `/health` | Check if vectorstore is ready |
| POST | `/upload` | Upload PDF + build FAISS index |
| POST | `/ask` | Ask a question, get answer + source pages |
| DELETE | `/reset` | Clear vectorstore, upload new PDF |
 
### Example API call
```bash
# Upload PDF
curl -X POST "http://localhost:8000/upload" \
     -F "file=@your_document.pdf"
 
# Ask a question
curl -X POST "http://localhost:8000/ask" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the main topic of this document?"}'
```
 
---
 
## Key Concepts Demonstrated
 
- **RAG (Retrieval-Augmented Generation)** — grounds LLM answers in your document
- **Vector embeddings** — converts text chunks to semantic vectors for similarity search
- **FAISS** — efficient local vector similarity search without a paid vector DB
- **LangChain RetrievalQA** — orchestrates retrieval + generation in one chain
- **Prompt engineering** — custom prompt template controls answer quality
- **FastAPI** — production-grade async API with automatic Swagger docs at `/docs`
---
 
## Author
 
**Chethana Keshava Shettigar**
- GitHub: [github.com/chethanakeshava](https://github.com/chethanakeshava)
- Portfolio: [chethanakeshava.com](https://chethanakeshava-portfolio.netlify.app)