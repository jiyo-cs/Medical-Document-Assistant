# MedicalRAG / MedNexus AI

A Windows desktop medical-document assistant using PySide6, Ollama, Qwen, Nomic embeddings, FAISS and PDF text extraction.

> **Important:** This is a document-retrieval assistant, not a medical professional. It can miss information or retrieve irrelevant passages. Do not use its output as a diagnosis or treatment decision. Scanned/image-only PDF pages are not OCR'd in this version.

## 1. Requirements

- Windows 10/11, 64-bit
- Python 3.12 (recommended)
- Ollama for Windows, running locally
- Ollama models:
  - `qwen2.5:7b`
  - `nomic-embed-text`

## 2. Install and run

Open PowerShell in this project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
python desktop_app.py
```

If PowerShell blocks virtual-environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Make sure Ollama is running before opening the app. You can test it with:

```powershell
ollama list
```

## 3. Use the application

1. Start `desktop_app.py`.
2. Choose **Upload PDF** and select one or more text-based PDF files.
3. Wait for processing to finish. The app extracts text, splits it into overlapping chunks, creates embeddings, and saves a FAISS index.
4. Ask questions about the uploaded documents.
5. Sources are displayed with the document filename and page number.
6. Uploading additional PDFs adds their chunks to the existing index. Re-selecting the same filename/page/text does not add duplicate chunks.

## 4. Data location and preservation

By default, user data is stored here on Windows:

```text
%LOCALAPPDATA%\MedicalRAG\
    chat_history.db
    medical_data\
        faiss.index
        chunks.json
```

The app attempts to migrate legacy data without overwriting existing files, including the former `C:\MedicalRAG_Data\medical_data` location and the project working directory.

For a portable/custom data folder, set `MEDICALRAG_DATA_DIR` before launching:

```powershell
$env:MEDICALRAG_DATA_DIR = "D:\MedicalRAG_Data"
python desktop_app.py
```

Keep this folder if you want to preserve conversations and the document index. The source archive does not contain your private chat database or medical PDF collection.

## 5. Main source files

| File | Responsibility |
|---|---|
| `desktop_app.py` | PySide6 interface, chat history, workers and saved-answer archive |
| `rag_pipeline.py` | PDF processing orchestration, embeddings, FAISS search and persistence |
| `pdf_loader.py` | Page-by-page PDF text extraction |
| `chunking.py` | Recursive text chunking with overlap |
| `embeddings.py` | Ollama embedding requests |
| `vector_store.py` | Build a FAISS index from embedded chunks |
| `retrieval.py` | Command-line search against the saved index |
| `llm.py` | Conversation-aware query rewriting and grounded answer generation |
| `app_paths.py` | Application data paths and legacy-data migration |

## 6. Troubleshooting

- **Cannot connect to Ollama:** open Ollama and check `ollama list`; the local API normally listens on `http://127.0.0.1:11434`.
- **Model not found:** run the two `ollama pull` commands above.
- **No readable text:** the selected PDF may be scanned or image-only. OCR is not included yet; use a text-searchable PDF.
- **Index mismatch/corruption:** close the app and make a backup of `%LOCALAPPDATA%\MedicalRAG` before attempting recovery. Do not delete the original folder until the backup is verified.
- **Slow processing:** embedding is performed locally, so large PDFs and the 7B model can take time depending on CPU/GPU and available memory.

## 7. Developer notes

- The standalone helper modules are import-safe; importing them does not immediately read or overwrite JSON files.
- `chunking.py`, `embeddings.py`, and `vector_store.py` also retain command-line helper workflows for development.
- This is a source-code package, not a self-contained portable EXE. Python, dependencies, Ollama and the required models must be installed separately.
