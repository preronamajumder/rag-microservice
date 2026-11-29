"""
Query the RAG system built by ingest.py.

Retrieves relevant chunks from Qdrant and generates an answer using a
local Ollama LLM, via a LangChain LCEL chain.

Usage:
    python query.py "What is the main theme of chapter 3?"
    python query.py            # interactive mode
"""

import argparse
from pathlib import Path

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from qdrant_client import QdrantClient

PROMPT_TEMPLATE = """You are a helpful assistant answering questions about a book.
Use only the following retrieved context to answer the question.
If the answer isn't in the context, say you don't know — don't make things up.

Context:
{context}

Question: {question}

Answer:"""


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def build_embeddings(embed_model, ollama_url="http://localhost:11434"):
    return OllamaEmbeddings(model=embed_model, base_url=ollama_url)


def build_llm(llm_model, ollama_url="http://localhost:11434"):
    return ChatOllama(model=llm_model, temperature=0, base_url=ollama_url)


def build_prompt(prompt_template: str = PROMPT_TEMPLATE):
    prompt = ChatPromptTemplate.from_template(prompt_template)
    required_variables = {"context", "question"}
    actual_variables = set(prompt.input_variables)
    if actual_variables != required_variables:
        missing = sorted(required_variables - actual_variables)
        unsupported = sorted(actual_variables - required_variables)
        raise ValueError(
            "Prompt must use exactly the {context} and {question} placeholders. "
            f"Missing: {missing}; unsupported: {unsupported}"
        )
    return prompt


def build_chain(
    collection_name,
    qdrant_url,
    embed_model,
    llm_model,
    k,
    ollama_url="http://localhost:11434",
    prompt_template: str = PROMPT_TEMPLATE,
):
    prompt = build_prompt(prompt_template)
    embeddings = build_embeddings(embed_model, ollama_url)
    client = QdrantClient(url=qdrant_url)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": k})

    llm = build_llm(llm_model, ollama_url)

    def prepare_input(value):
        if isinstance(value, dict):
            question = value["question"]
            docs = value["retrieved_docs"]
        else:
            question = value
            docs = retriever.invoke(question)
        return {"context": format_docs(docs), "question": question}

    chain = RunnableLambda(prepare_input) | prompt | llm | StrOutputParser()
    return chain, retriever


def query_with_sources(chain, retriever, question: str):
    docs = retriever.invoke(question)
    answer = chain.invoke({"question": question, "retrieved_docs": docs})
    return answer, docs


def ask(chain, retriever, question: str):
    answer, sources = query_with_sources(chain, retriever, question)
    print("\nAnswer:\n" + answer)

    print("\n--- Retrieved chunks ---")
    for i, doc in enumerate(sources, 1):
        preview = doc.page_content[:150].replace("\n", " ")
        print(f"[{i}] {preview}...")


def main():
    parser = argparse.ArgumentParser(description="Query the PDF RAG system")
    parser.add_argument("question", nargs="?", help="Question to ask (omit for interactive mode)")
    parser.add_argument("--collection", default="book_agatha_christie", help="Qdrant collection name")
    parser.add_argument("--qdrant-url", default="http://localhost:6333", help="Qdrant server URL")
    parser.add_argument("--embed-model", default="nomic-embed-text", help="Ollama embedding model")
    parser.add_argument("--llm-model", default="llama3.1", help="Ollama chat model")
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama server URL")
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to retrieve")
    parser.add_argument(
        "--prompt-file",
        type=Path, default="./data/prompt.txt",
        help="UTF-8 file containing a prompt with {context} and {question} placeholders",
    )
    args = parser.parse_args()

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
        args.k,
        args.ollama_url,
        prompt_template,
    )

    if args.question:
        ask(chain, retriever, args.question)
    else:
        print("Interactive mode. Type 'exit' to quit.")
        while True:
            q = input("\nYour question: ").strip()
            if q.lower() in ("exit", "quit"):
                break
            if q:
                ask(chain, retriever, q)


if __name__ == "__main__":
    main()
