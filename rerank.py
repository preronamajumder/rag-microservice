"""Standalone cross-encoder reranking for LangChain documents."""

import argparse
import math
from functools import lru_cache
from pathlib import Path
from typing import List, Sequence, Tuple

from langchain_core.documents import Document

from query import PROMPT_TEMPLATE, build_chain

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def rerank_documents(
    query: str,
    documents: Sequence[Document],
    top_k: int = 5,
    model_name: str = DEFAULT_RERANKER_MODEL,
) -> List[Tuple[Document, float]]:
    """Return the top-k documents sorted by cross-encoder relevance score."""
    if not query.strip():
        raise ValueError("query must not be empty")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not documents:
        return []

    model = _load_cross_encoder(model_name)
    pairs = [(query, document.page_content) for document in documents]
    scores = model.predict(pairs)
    if len(scores) != len(documents):
        raise ValueError(
            f"Reranker returned {len(scores)} scores for {len(documents)} documents"
        )

    ranked = []
    for document, score in zip(documents, scores):
        numeric_score = float(score)
        if not math.isfinite(numeric_score):
            raise ValueError("Reranker returned a non-finite score")
        ranked.append((document, numeric_score))

    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked[:top_k]


def query_with_reranking(
    question: str,
    chain,
    retriever,
    top_k: int = 5,
    model_name: str = DEFAULT_RERANKER_MODEL,
) -> Tuple[str, List[Tuple[Document, float]]]:
    candidates = retriever.invoke(question)
    ranked_documents = rerank_documents(
        question, candidates, top_k=top_k, model_name=model_name
    )
    answer = chain.invoke(
        {
            "question": question,
            "retrieved_docs": [document for document, _ in ranked_documents],
        }
    )
    return answer, ranked_documents


def main():
    parser = argparse.ArgumentParser(
        description="Query Qdrant and rerank retrieved chunks before answering"
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to ask (omit for interactive mode)",
    )
    parser.add_argument("--collection", default="book_rag", help="Qdrant collection name")
    parser.add_argument(
        "--qdrant-url", default="http://localhost:6333", help="Qdrant server URL"
    )
    parser.add_argument(
        "--embed-model", default="nomic-embed-text", help="Ollama embedding model"
    )
    parser.add_argument("--llm-model", default="llama3.1", help="Ollama chat model")
    parser.add_argument(
        "--ollama-url", default="http://localhost:11434", help="Ollama server URL"
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Number of Qdrant candidates to retrieve before reranking",
    )
    parser.add_argument(
        "--k", type=int, default=5, help="Number of reranked chunks sent to the LLM"
    )
    parser.add_argument(
        "--reranker-model",
        default=DEFAULT_RERANKER_MODEL,
        help="Sentence Transformers cross-encoder model",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        help="UTF-8 file containing a prompt with {context} and {question} placeholders",
    )
    args = parser.parse_args()

    if args.candidate_k < 1:
        parser.error("--candidate-k must be at least 1")
    if args.k < 1:
        parser.error("--k must be at least 1")
    if args.k > args.candidate_k:
        parser.error("--k cannot be greater than --candidate-k")

    prompt_template = PROMPT_TEMPLATE
    if args.prompt_file is not None:
        try:
            prompt_template = args.prompt_file.read_text(encoding="utf-8-sig")
        except OSError as error:
            parser.error(f"Could not read prompt file '{args.prompt_file}': {error}")

    chain, retriever = build_chain(
        args.collection,
        args.qdrant_url,
        args.embed_model,
        args.llm_model,
        args.candidate_k,
        args.ollama_url,
        prompt_template,
    )

    def ask(question: str):
        answer, ranked_documents = query_with_reranking(
            question,
            chain,
            retriever,
            top_k=args.k,
            model_name=args.reranker_model,
        )
        print("\nAnswer:\n" + answer)
        print("\n--- Reranked chunks ---")
        for rank, (document, score) in enumerate(ranked_documents, start=1):
            page = document.metadata.get("page_label", document.metadata.get("page"))
            chunk_id = document.metadata.get("chunk_id", "unknown")
            preview = document.page_content[:200].replace("\n", " ")
            print(
                f"[{rank}] score={score:.4f} page={page} "
                f"chunk_id={chunk_id}: {preview}..."
            )

    if args.question:
        ask(args.question)
    else:
        print("Interactive mode. Type 'exit' to quit.")
        while True:
            question = input("\nYour question: ").strip()
            if question.lower() in ("exit", "quit"):
                break
            if question:
                ask(question)


if __name__ == "__main__":
    main()
