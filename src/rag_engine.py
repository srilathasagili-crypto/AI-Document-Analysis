"""
rag_engine.py
-------------
Builds and queries a Retrieval-Augmented Generation (RAG) pipeline using
LangChain + ChromaDB for PDF / DOCX documents.
"""

import uuid
from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

from src.config import (
    OPENAI_API_KEY,
    OPENAI_CHAT_MODEL,
    OPENAI_EMBEDDING_MODEL,
    LLM_TEMPERATURE,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    RETRIEVER_TOP_K,
)


class RAGEngine:
    """
    Wraps a Chroma vector store + a conversational retrieval chain.
    Each chatbot "session" (browser session) gets its own isolated
    in-memory collection so different users' documents never mix.
    """

    def __init__(self, collection_name: Optional[str] = None):
        self.collection_name = collection_name or f"session_{uuid.uuid4().hex[:8]}"
        self.embeddings = OpenAIEmbeddings(
            model=OPENAI_EMBEDDING_MODEL,
            api_key=OPENAI_API_KEY,
        )
        self.vectorstore: Optional[Chroma] = None
        self.chain: Optional[ConversationalRetrievalChain] = None
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
        )
        self.indexed_files: List[str] = []

    def _build_chain(self):
        llm = ChatOpenAI(
            model=OPENAI_CHAT_MODEL,
            temperature=LLM_TEMPERATURE,
            api_key=OPENAI_API_KEY,
        )
        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": RETRIEVER_TOP_K}
        )
        self.chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=retriever,
            memory=self.memory,
            return_source_documents=True,
        )

    def add_documents(self, documents: List[Document], source_file: str):
        """Split documents into chunks, embed them, and add to the vector store."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        chunks = splitter.split_documents(documents)

        if not chunks:
            return

        if self.vectorstore is None:
            self.vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                collection_name=self.collection_name,
            )
        else:
            self.vectorstore.add_documents(chunks)

        self._build_chain()
        if source_file not in self.indexed_files:
            self.indexed_files.append(source_file)

    def has_documents(self) -> bool:
        return self.vectorstore is not None

    def ask(self, question: str) -> dict:
        """
        Ask a question against the indexed documents.
        Returns {"answer": str, "sources": [filenames]}
        """
        if self.chain is None:
            return {
                "answer": "No documents have been indexed yet. Please upload a PDF or DOCX file first.",
                "sources": [],
            }

        result = self.chain.invoke({"question": question})
        answer = result.get("answer", "")

        sources = []
        for doc in result.get("source_documents", []):
            name = doc.metadata.get("source_file", "unknown")
            page = doc.metadata.get("page")
            label = f"{name} (page {page + 1})" if page is not None else name
            if label not in sources:
                sources.append(label)

        return {"answer": answer, "sources": sources}
