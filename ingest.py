"""
Ingest a PDF (e.g. a book) into Qdrant — pure LangChain pipeline.

- LangChain's PyPDFLoader handles PDF loading.
- LangChain's RecursiveCharacterTextSplitter handles chunking.
- LangChain + Ollama handle embeddings and writing to Qdrant.

Usage:
    python ingest.py path/to/book.pdf
    python ingest.py path/to/book.pdf --collection mybook --chunk-size 800
"""

import argparse
import hashlib
import json
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams


def load_and_chunk_pdf(pdf_path: str, chunk_size: int = 1024, chunk_overlap: int = 200):
    """Load interior PDF pages and split them into overlapping chunks."""
    loader = PyPDFLoader(pdf_path)
    # pages = loader.load() # Load all pages, including cover and back cover
    pages = loader.load()[1:-1] #ignore bookcover and last page

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    docs = splitter.split_documents(pages)
    page_chunks = {}
    for doc in docs:
        page = str(doc.metadata.get("page", "unknown"))
        page_chunks[page] = page_chunks.get(page, 0) + 1
        identity = f"{page}\0{page_chunks[page]}\0{doc.page_content}"
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        doc.metadata["chunk_id"] = f"chunk-{digest}"
    return docs


def write_chunk_manifest(docs, output_path: Path, collection_name: str):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as manifest_file:
        for doc in docs:
            chunk_id = doc.metadata.get("chunk_id")
            if not chunk_id:
                raise ValueError("Cannot write manifest: a chunk has no chunk_id")
            record = {
                "collection": collection_name,
                "chunk_id": chunk_id,
                "source": doc.metadata.get("source"),
                "page": doc.metadata.get("page"),
                "page_label": doc.metadata.get("page_label"),
                "content": doc.page_content,
            }
            manifest_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_qdrant_index(
    docs,
    collection_name: str,
    qdrant_url: str,
    embed_model: str,
    ollama_url: str = "http://localhost:11434",
    embeddings=None,
):
    """Embed documents with an Ollama embedding model and upsert into Qdrant."""
    if embeddings is None:
        embeddings = OllamaEmbeddings(model=embed_model, base_url=ollama_url)
    client = QdrantClient(url=qdrant_url)

    # Probe the embedding dimension so the collection is created with the right size.
    dim = len(embeddings.embed_query("dimension probe"))

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        print(f"Created Qdrant collection '{collection_name}' (dim={dim})")

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )

    vector_store.add_documents(docs)
    print(f"Indexed {len(docs)} chunks into collection '{collection_name}'")


def main():
    parser = argparse.ArgumentParser(description="Ingest a PDF into Qdrant for RAG")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    parser.add_argument("--collection", default="book_rag", help="Qdrant collection name")
    parser.add_argument("--qdrant-url", default="http://localhost:6333", help="Qdrant server URL")
    parser.add_argument("--embed-model", default="nomic-embed-text", help="Ollama embedding model")
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama server URL")
    parser.add_argument("--chunk-size", type=int, default=1024, help="Chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap in characters")
    parser.add_argument(
        "--manifest",
        help="JSONL file path or directory for the chunk manifest",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Write the chunk manifest without indexing documents into Qdrant",
    )
    args = parser.parse_args()

    if not Path(args.pdf_path).exists():
        raise FileNotFoundError(f"PDF not found: {args.pdf_path}")

    docs = load_and_chunk_pdf(args.pdf_path, args.chunk_size, args.chunk_overlap)
    if not args.manifest_only:
        build_qdrant_index(
            docs, args.collection, args.qdrant_url, args.embed_model, args.ollama_url
        )
    default_manifest_name = f"{Path(args.pdf_path).stem}_{args.collection}_chunks.jsonl"
    if args.manifest:
        manifest_path = Path(args.manifest)
        if manifest_path.is_dir() or not manifest_path.suffix:
            manifest_path.mkdir(parents=True, exist_ok=True)
            manifest_path /= default_manifest_name
    else:
        manifest_path = Path(default_manifest_name)
    write_chunk_manifest(docs, manifest_path, args.collection)
    print(f"Wrote chunk manifest to '{manifest_path}'")


if __name__ == "__main__":
    main()
