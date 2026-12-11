# 📄 Document Q&A Chatbot (RAG)

A web app where you upload PDFs and ask questions about them. Answers come only from your documents, with the source file and page shown for every answer.

## How it works

PDF → text extraction (PyPDF) → chunking (500 chars, 50 overlap) → Gemini embeddings (768 dims) → ChromaDB (cosine distance) → question embedding → top-3 chunks → prompt → Gemini Flash → answer + sources

## Tech stack

Python · Streamlit · PyPDF · LangChain text splitters · Google Gen AI SDK (`google-genai`) · Gemini Embedding 2 · Gemini Flash · ChromaDB · python-dotenv

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface |
| `rag_pipeline.py` | PDF extraction, chunking, embeddings, ChromaDB, retrieval, answer generation |
| `config.py` | All settings and API key loading |
| `requirements.txt` | Python dependencies |

## Run locally (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file (never commit it):

```
GEMINI_API_KEY=your_api_key
```

Get a free key at https://aistudio.google.com/apikey, then run:

```powershell
streamlit run app.py
```

## Deploy

Deployed on Streamlit Community Cloud. Add `GEMINI_API_KEY` in the app's **Secrets** settings:

```toml
GEMINI_API_KEY = "your_api_key"
```

## Limitations

- Works with text-based PDFs only (no OCR for scanned PDFs yet).
- On Streamlit Community Cloud the local ChromaDB storage is temporary: documents must be re-uploaded after the app restarts.
- No chat memory: each question is answered independently.
- Free-tier API limits apply.