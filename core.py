"""Core RAG pipeline: document ingestion + retrieval-augmented answering."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

load_dotenv()

# ---------------------------------------------------------------------------
# Embeddings + LLM (cached singletons)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def get_llm():
    return ChatMistralAI(model="mistral-small-latest", temperature=0.2)


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def load_documents(file_paths: List[str]):
    """Load raw documents from supported file types (pdf, txt)."""
    docs = []
    for path in file_paths:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(path)
        else:
            loader = TextLoader(path, encoding="utf-8")
        docs.extend(loader.load())
    return docs


def build_vector_store(file_paths: List[str], chunk_size: int = 1000, chunk_overlap: int = 200):
    """Chunk documents, embed them and build a FAISS vector store."""
    documents = load_documents(file_paths)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    # attach chunk index metadata for traceability
    for i, c in enumerate(chunks):
        c.metadata.setdefault("chunk_id", i)

    vs = FAISS.from_documents(chunks, get_embeddings())
    return vs, len(chunks), len(documents)


# ---------------------------------------------------------------------------
# Retrieval + answering
# ---------------------------------------------------------------------------
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Answer the user's question using ONLY the "
     "provided context. If the answer is not in the context, say you don't know. "
     "Cite the source file/page when possible."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def answer_query(vector_store: FAISS, question: str, k: int = 4, mode: str = "concise"):
    """Retrieve top-k chunks and generate an answer in the requested mode."""
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    retrieved = retriever.invoke(question)

    context = "\n\n---\n\n".join(
        f"[{d.metadata.get('source', 'doc')} | page {d.metadata.get('page', '-')}] "
        f"{d.page_content}"
        for d in retrieved
    )

    mode_instruction = {
        "concise": "Keep the answer short and direct (2-3 sentences).",
        "detailed": "Give a thorough, well-structured answer with bullet points.",
        "bullets": "Answer strictly as bullet points.",
    }.get(mode, "concise")

    final_prompt = PROMPT.invoke({
        "context": context,
        "question": f"{question}\n\nStyle: {mode_instruction}",
    })
    response = get_llm().invoke(final_prompt)
    return response.content, retrieved
