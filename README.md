# RAG Document Chatbot

Upload your own documents (PDF/TXT/MD) and ask questions in natural language.
Answers are grounded in the uploaded content, with citations to source chunks.
Users can choose how many chunks to retrieve (top-k) and the answer mode
(concise / detailed / bullets).

## Stack
- LangChain (loaders, text splitters, chains)
- FAISS vector store
- HuggingFace sentence-transformers embeddings (all-MiniLM-L6-v2)
- Mistral AI LLM (mistral-small-latest)
- Streamlit UI

## Setup

1. Clone the repo and install dependencies:

```bash
pip install -r requirements.txt
```

2. Create a `.env` file (see `.env.example`) with your Mistral API key:

```bash
MISTRAL_API_KEY=your_mistral_api_key_here
```

Get a free key at https://console.mistral.ai/api-keys/.

## Run

```bash
streamlit run app.py
```

## Features
- Upload PDF / TXT / MD documents
- Chunk-size & overlap controls
- Top-k retrieval slider
- Answer modes: concise / detailed / bullets
- Citations with source file + page and retrieved chunks

