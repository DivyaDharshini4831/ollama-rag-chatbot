"""
ingest.py
---------
Handles turning an uploaded document into searchable vector chunks.

Pipeline: load file -> split into chunks -> embed -> store in Chroma (on disk)
"""

import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = "chroma_db"

# Embedding model - converts text into vectors that capture meaning.
# Runs locally via Ollama - free, no API key needed.
# Make sure you've run: ollama pull nomic-embed-text
embeddings = OllamaEmbeddings(model="nomic-embed-text")


def get_vectorstore() -> Chroma:
    """Returns a handle to the persistent Chroma vector store."""
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)


def _load_document(filepath: str):
    """Pick the right LangChain loader based on file extension."""
    ext = filepath.rsplit(".", 1)[-1].lower()

    if ext == "pdf":
        loader = PyPDFLoader(filepath)
    elif ext == "docx":
        loader = Docx2txtLoader(filepath)
    elif ext == "txt":
        loader = TextLoader(filepath, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: .{ext}")

    return loader.load()


def ingest_document(filepath: str) -> int:
    """
    Loads a document, splits it into overlapping chunks, embeds each chunk,
    and stores it in the vector database.

    Returns the number of chunks added.
    """
    docs = _load_document(filepath)

    # RecursiveCharacterTextSplitter tries to split on paragraph breaks first,
    # then sentences, then words - so chunks stay as semantically coherent
    # as possible instead of cutting mid-sentence.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,      # ~1000 characters per chunk
        chunk_overlap=200,    # 200 characters repeated between chunks so
                               # context isn't lost right at a chunk boundary
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # Attach metadata so we can cite sources later when answering questions.
    source_name = os.path.basename(filepath)
    for i, chunk in enumerate(chunks):
        chunk.metadata["source_file"] = source_name
        chunk.metadata["chunk_id"] = i

    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)

    return len(chunks)


if __name__ == "__main__":
    # Quick manual test: place a file named test.pdf in this folder and run:
    #   python ingest.py
    import sys

    test_file = sys.argv[1] if len(sys.argv) > 1 else "test.pdf"
    if not os.path.exists(test_file):
        print(f"No file found at {test_file}. Pass a path: python ingest.py yourfile.pdf")
    else:
        n = ingest_document(test_file)
        print(f"Ingested {n} chunks from {test_file}")

        vs = get_vectorstore()
        results = vs.similarity_search("what is this document about?", k=3)
        print("\nSample retrieval test:")
        for r in results:
            print(f"- {r.metadata} -> {r.page_content[:100]}...")
