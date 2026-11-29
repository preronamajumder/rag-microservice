"""Evaluate retrieval and answer quality for the local RAG pipeline."""

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import List, Optional, Type

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    DiscreteMetric,
    FactualCorrectness,
    Faithfulness,
)

from query import (
    PROMPT_TEMPLATE,
    build_chain,
    build_embeddings,
    build_llm,
    query_with_sources,
)


def load_dataset(path: Path) -> List[dict]:
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as dataset_file:
            data = json.load(dataset_file)
        if not isinstance(data, list):
            raise ValueError(f"{path} must contain a JSON array of evaluation records")
        source_records = enumerate(data, start=1)
    else:
        source_records = []
        with path.open(encoding="utf-8") as dataset_file:
            for line_number, line in enumerate(dataset_file, start=1):
                if line.strip():
                    source_records.append((line_number, json.loads(line)))

    records = []
    for record_number, record in source_records:
        location = f"{path}:{record_number}"
        if not isinstance(record, dict):
            raise ValueError(f"{location} must be a JSON object")
        if not record.get("question") or not record.get("reference"):
            raise ValueError(
                f"{location} must include non-empty 'question' and 'reference' fields"
            )
        relevant_ids = record.get("relevant_context_ids", [])
        if not isinstance(relevant_ids, list):
            raise ValueError(
                f"{location} field 'relevant_context_ids' must be a JSON array"
            )
        records.append(record)
    if not records:
        raise ValueError(f"No evaluation records found in {path}")
    return records


def precision_at_k(
    retrieved_ids: List[str], relevant_ids: List[str], k: int
) -> Optional[float]:
    if not relevant_ids:
        return None

    relevant = set(relevant_ids)
    hits = sum(chunk_id in relevant for chunk_id in retrieved_ids[:k])
    return hits / k


def recall_at_k(
    retrieved_ids: List[str], relevant_ids: List[str], k: int
) -> Optional[float]:
    if not relevant_ids:
        return None

    relevant = set(relevant_ids)
    retrieved = set(retrieved_ids[:k])
    return len(retrieved & relevant) / len(relevant)


def mrr_at_k(
    retrieved_ids: List[str], relevant_ids: List[str], k: int
) -> Optional[float]:
    if not relevant_ids:
        return None

    relevant = set(relevant_ids)
    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in relevant:
            return 1 / rank
    return 0.0


def retrieval_diagnostics(
    retrieved_ids: List[str], relevant_ids: List[str], k: int
) -> dict:
    relevant = set(relevant_ids)
    retrieved_at_k = retrieved_ids[:k]
    matched_ids = [chunk_id for chunk_id in retrieved_at_k if chunk_id in relevant]
    first_relevant_rank = next(
        (
            rank
            for rank, chunk_id in enumerate(retrieved_at_k, start=1)
            if chunk_id in relevant
        ),
        None,
    )
    return {
        "cutoff_k": k,
        "relevant_context_ids": relevant_ids,
        "relevant_context_count": len(relevant),
        "retrieved_count": len(retrieved_ids),
        "retrieved_relevant_ids_at_k": matched_ids,
        "hit_count_at_k": len(matched_ids),
        "unique_relevant_hits_at_k": len(set(matched_ids)),
        "precision_denominator": k,
        "recall_denominator": len(relevant),
        "first_relevant_rank": first_relevant_rank,
        "mrr_at_k": mrr_at_k(retrieved_ids, relevant_ids, k),
        "precision_at_k": precision_at_k(retrieved_ids, relevant_ids, k),
        "recall_at_k": recall_at_k(retrieved_ids, relevant_ids, k),
    }


def metric_value(result) -> float:
    return float(result.value)


class OllamaStructuredOutputAdapter:
    def __init__(self, llm: BaseChatModel):
        self._llm = llm

    async def agenerate(self, prompt: str, response_model: Type[BaseModel]) -> BaseModel:
        result = await self._llm.with_structured_output(response_model).ainvoke(prompt)
        if not isinstance(result, response_model):
            raise TypeError(
                f"Ollama returned {type(result).__name__}; expected "
                f"{response_model.__name__}"
            )
        return result


async def evaluate_record(record, chain, retriever, metrics, k: int) -> dict:
    question = record["question"]
    reference = record["reference"]
    answer, docs = query_with_sources(chain, retriever, question)
    contexts = [doc.page_content for doc in docs]
    retrieved_ids = []
    for doc in docs:
        chunk_id = doc.metadata.get("chunk_id")
        if not chunk_id:
            raise ValueError(
                "Retrieved Qdrant document has no chunk_id. Re-ingest the PDF with the updated "
                "ingest.py into a clean collection before running ID-based retrieval metrics."
            )
        retrieved_ids.append(str(chunk_id))

    relevant_ids = [str(chunk_id) for chunk_id in record.get("relevant_context_ids", [])]
    retrieval_metrics = retrieval_diagnostics(retrieved_ids, relevant_ids, k)
    metric_sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts,
        reference=reference,
    )
    scores = {}
    scores["faithfulness"] = await metrics["faithfulness"].single_turn_ascore(
        metric_sample
    )
    scores["context_precision"] = await metrics[
        "context_precision"
    ].single_turn_ascore(metric_sample)
    scores["context_recall"] = await metrics["context_recall"].single_turn_ascore(
        metric_sample
    )
    scores["factual_correctness"] = await metrics[
        "factual_correctness"
    ].single_turn_ascore(metric_sample)
    scores["answer_relevancy"] = await metrics[
        "answer_relevancy"
    ].single_turn_ascore(metric_sample)
    scores["completeness"] = metric_value(
        await metrics["completeness"].ascore(
            user_input=question,
            response=answer,
            reference=reference,
            llm=metrics["discrete_llm"],
        )
    )
    scores["coherence"] = metric_value(
        await metrics["coherence"].ascore(
            user_input=question,
            response=answer,
            llm=metrics["discrete_llm"],
        )
    )

    return {
        "question_id": record.get("question_id"),
        "question": question,
        "question_type": record.get("question_type"),
        "is_answerable": record.get("is_answerable"),
        "reference": reference,
        "response": answer,
        "relevant_context_ids": relevant_ids,
        "retrieved_chunks": [
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "source": doc.metadata.get("source"),
                "page": doc.metadata.get("page"),
                "page_label": doc.metadata.get("page_label"),
                "content": doc.page_content,
            }
            for rank, (doc, chunk_id) in enumerate(zip(docs, retrieved_ids), start=1)
        ],
        "retrieval_metrics": retrieval_metrics,
        "quality_metrics": scores,
    }


async def run_evaluation(args, records) -> List[dict]:
    judge_model = build_llm(args.judge_model, args.ollama_url)
    judge_llm = LangchainLLMWrapper(judge_model)
    judge_embeddings = LangchainEmbeddingsWrapper(
        build_embeddings(args.embed_model, args.ollama_url)
    )
    metrics = {
        "discrete_llm": OllamaStructuredOutputAdapter(judge_model),
        "faithfulness": Faithfulness(llm=judge_llm),
        "context_precision": ContextPrecision(llm=judge_llm),
        "context_recall": ContextRecall(llm=judge_llm),
        "factual_correctness": FactualCorrectness(llm=judge_llm),
        "answer_relevancy": AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings),
        "completeness": DiscreteMetric(
            name="completeness",
            allowed_values=[1, 2, 3, 4, 5],
            prompt="""Rate how completely the response answers the question, using the reference
as the expected content. Score 1 if it omits most important information; 3 if it answers the
main point but misses notable details; 5 if it covers all important points without irrelevant
padding. Use 2 or 4 for intermediate cases.

Question: {user_input}
Reference: {reference}
Response: {response}

Respond with only one integer from 1 to 5.""",
        ),
        "coherence": DiscreteMetric(
            name="coherence",
            allowed_values=[1, 2, 3, 4, 5],
            prompt="""Rate the response's coherence and organization. Score 1 if it is incoherent
or contradictory; 3 if understandable but unevenly organized; 5 if clear, logically ordered,
and consistent. Use 2 or 4 for intermediate cases.

Question: {user_input}
Response: {response}

Respond with only one integer from 1 to 5.""",
        ),
    }

    chain, retriever = build_chain(
        args.collection,
        args.qdrant_url,
        args.embed_model,
        args.llm_model,
        args.k,
        args.ollama_url,
        args.prompt_template,
    )
    results = []
    for index, record in enumerate(records, start=1):
        print(f"Evaluating {index}/{len(records)}: {record['question']}")
        results.append(await evaluate_record(record, chain, retriever, metrics, args.k))
    return results


def summarize_results(results: List[dict], k: int) -> dict:
    score_names = [
        "mrr",
        "precision",
        "recall",
        "context_precision",
        "context_recall",
        "faithfulness",
        "factual_correctness",
        "answer_relevancy",
        "completeness",
        "coherence",
    ]
    summary = {}
    for name in score_names:
        if name in {"mrr", "precision", "recall"}:
            metric_name = f"{name}_at_k"
            values = [
                row["retrieval_metrics"][metric_name]
                for row in results
                if row["retrieval_metrics"][metric_name] is not None
            ]
        else:
            values = [
                row["quality_metrics"][name]
                for row in results
                if row["quality_metrics"][name] is not None
            ]
        output_name = f"{name}@{k}" if name in {"mrr", "precision", "recall"} else name
        summary[output_name] = round(mean(values), 4) if values else None
    return summary


def evaluate_dataset(
    dataset_path,
    collection: str,
    k: int = 4,
    qdrant_url: str = "http://localhost:6333",
    ollama_url: str = "http://localhost:11434",
    llm_model: str = "llama3.1",
    judge_model: str = "llama3.1",
    embed_model: str = "nomic-embed-text",
    prompt_template: str = PROMPT_TEMPLATE,
):
    if k < 1:
        raise ValueError("k must be at least 1")

    args = argparse.Namespace(
        collection=collection,
        k=k,
        qdrant_url=qdrant_url,
        ollama_url=ollama_url,
        llm_model=llm_model,
        judge_model=judge_model,
        embed_model=embed_model,
        prompt_template=prompt_template,
    )
    records = load_dataset(Path(dataset_path))
    results = asyncio.run(run_evaluation(args, records))
    return results, summarize_results(results, k)


def write_evaluation_report(
    results: List[dict],
    summary: dict,
    dataset_path: str,
    collection: str,
    k: int,
    qdrant_url: str,
    ollama_url: str,
    llm_model: str,
    judge_model: str,
    embed_model: str,
    output_path: Optional[str] = None,
    prompt_template: str = PROMPT_TEMPLATE,
) -> Path:
    if output_path is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output_path = str(Path("evaluation") / f"evaluation_results_{timestamp}.json")

    report_path = Path(output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "dataset": str(Path(dataset_path).resolve()),
            "collection": collection,
            "k": k,
            "qdrant_url": qdrant_url,
            "ollama_url": ollama_url,
            "llm_model": llm_model,
            "judge_model": judge_model,
            "embed_model": embed_model,
        },
        "prompt_template": prompt_template,
        "summary": summary,
        "results": results,
    }
    with report_path.open("w", encoding="utf-8") as output_file:
        json.dump(report, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")
    return report_path


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline using Ragas")
    parser.add_argument("--dataset", default="evaluation_dataset.jsonl", help="Reviewed JSONL evaluation set")
    parser.add_argument(
        "--output",
        default=None,
        help="Output path for the detailed JSON report (default includes a UTC timestamp)",
    )
    parser.add_argument("--collection", default="book_agatha_christie", help="Qdrant collection name")
    parser.add_argument("--qdrant-url", default="http://localhost:6333", help="Qdrant server URL")
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama server URL")
    parser.add_argument("--llm-model", default="llama3.1", help="RAG answer model")
    parser.add_argument("--judge-model", default="llama3.1", help="Ollama model used by Ragas")
    parser.add_argument("--embed-model", default="nomic-embed-text", help="Ollama embedding model")
    parser.add_argument("--k", type=int, default=5, help="Top-k retrieval cutoff")
    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1")
    results, summary = evaluate_dataset(
        args.dataset,
        args.collection,
        args.k,
        args.qdrant_url,
        args.ollama_url,
        args.llm_model,
        args.judge_model,
        args.embed_model,
        prompt_template=PROMPT_TEMPLATE,
    )

    output_path = write_evaluation_report(
        results=results,
        summary=summary,
        dataset_path=args.dataset,
        collection=args.collection,
        k=args.k,
        qdrant_url=args.qdrant_url,
        ollama_url=args.ollama_url,
        llm_model=args.llm_model,
        judge_model=args.judge_model,
        embed_model=args.embed_model,
        output_path=args.output,
    )

    print(f"Saved detailed evaluation report to {output_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
