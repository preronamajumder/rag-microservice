"""Streamlit page for running and viewing RAG evaluation metrics."""

import json
import os
from pathlib import Path

import streamlit as st

from evaluate_rag import evaluate_dataset, write_evaluation_report

BASELINE_PROMPT_PATH = Path(__file__).resolve().parent.parent / "data" / "prompt.txt"
try:
    baseline_prompt = BASELINE_PROMPT_PATH.read_text(encoding="utf-8-sig")
    baseline_prompt_error = None
except OSError as error:
    baseline_prompt = ""
    baseline_prompt_error = str(error)


def format_score(metric_name: str, value, signed: bool = False) -> str:
    if not isinstance(value, (int, float)):
        return "N/A"
    if metric_name in {"completeness", "coherence"}:
        return f"{value:+g}" if signed else f"{value:g}"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


st.title("Evaluate RAG")
st.write("Run the evaluation against your golden dataset and view average metrics.")

with st.expander("Baseline prompt", expanded=True):
    if baseline_prompt_error:
        st.error(f"Could not read `{BASELINE_PROMPT_PATH}`: {baseline_prompt_error}")
    else:
        st.caption(f"Loaded from `{BASELINE_PROMPT_PATH}`")
        st.code(baseline_prompt, language="text")

with st.form("evaluation_form"):
    dataset_path = st.text_input(
        "Golden dataset file",
        value=os.getenv("EVAL_DATASET", "evaluation/evaluation_dataset.jsonl"),
    )
    collection = st.text_input(
        "Qdrant collection",
        value=os.getenv("DEFAULT_COLLECTION", "book_agatha_christie"),
    )
    llm_model = st.text_input(
        "Generation model",
        value=os.getenv("LLM_MODEL", "llama3.1"),
    )
    embed_model = st.text_input(
        "Embedding model",
        value=os.getenv("EMBED_MODEL", "nomic-embed-text"),
    )
    k = st.number_input(
        "K",
        min_value=1,
        value=int(os.getenv("EVALUATION_K", "5")),
        step=1,
    )
    prompt_template = st.text_area(
        "Generation prompt",
        value=baseline_prompt,
        height=260,
        help="Keep the {context} and {question} placeholders in the prompt.",
    )
    baseline_report_path = st.text_input(
        "Baseline report JSON path (optional)",
        help="Leave blank for the first run; paste a previous evaluation report path to compare scores.",
    )
    submitted = st.form_submit_button("Evaluate")

if submitted:
    for key in (
        "evaluation_summary",
        "evaluation_report_path",
        "baseline_summary",
        "baseline_metadata",
        "baseline_prompt",
        "baseline_report_path",
    ):
        st.session_state.pop(key, None)
    if not dataset_path.strip():
        st.error("Enter the path to your golden dataset.")
    elif not collection.strip():
        st.error("Enter the Qdrant collection name.")
    elif not llm_model.strip():
        st.error("Enter the generation model name.")
    elif not embed_model.strip():
        st.error("Enter the embedding model name.")
    elif not prompt_template.strip():
        st.error("Enter a generation prompt.")
    else:
        with st.spinner("Running evaluation. This may take a while..."):
            try:
                baseline_report = None
                if baseline_report_path.strip():
                    with Path(baseline_report_path.strip().strip('"')).open(
                        encoding="utf-8"
                    ) as baseline_file:
                        baseline_report = json.load(baseline_file)
                    if (
                        not isinstance(baseline_report, dict)
                        or not isinstance(baseline_report.get("summary"), dict)
                    ):
                        raise ValueError(
                            "Baseline report must be a JSON evaluation report with a summary object."
                        )
                    baseline_metadata = baseline_report.get("metadata", {})
                    if not isinstance(baseline_metadata, dict):
                        raise ValueError(
                            "Baseline report metadata must be a JSON object."
                        )
                    baseline_prompt_from_report = baseline_report.get(
                        "prompt_template",
                        baseline_metadata.get("prompt_template"),
                    )
                    if baseline_prompt_from_report is not None and not isinstance(
                        baseline_prompt_from_report, str
                    ):
                        raise ValueError(
                            "Baseline report prompt_template must be a string."
                        )

                qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
                ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
                judge_model = os.getenv("JUDGE_MODEL", "llama3.1")
                results, summary = evaluate_dataset(
                    dataset_path=dataset_path.strip(),
                    collection=collection.strip(),
                    k=int(k),
                    qdrant_url=qdrant_url,
                    ollama_url=ollama_url,
                    llm_model=llm_model,
                    judge_model=judge_model,
                    embed_model=embed_model,
                    prompt_template=prompt_template,
                )
                report_path = write_evaluation_report(
                    results=results,
                    summary=summary,
                    dataset_path=dataset_path.strip(),
                    collection=collection.strip(),
                    k=int(k),
                    qdrant_url=qdrant_url,
                    ollama_url=ollama_url,
                    llm_model=llm_model,
                    judge_model=judge_model,
                    embed_model=embed_model,
                    prompt_template=prompt_template,
                )
            except (OSError, ValueError) as error:
                st.error(str(error))
            else:
                st.session_state["evaluation_summary"] = summary
                st.session_state["evaluation_report_path"] = str(report_path)
                st.session_state["baseline_summary"] = (
                    baseline_report["summary"] if baseline_report else None
                )
                st.session_state["baseline_metadata"] = (
                    baseline_report.get("metadata", {}) if baseline_report else {}
                )
                st.session_state["baseline_prompt"] = (
                    baseline_prompt_from_report if baseline_report else None
                )
                st.session_state["baseline_report_path"] = (
                    baseline_report_path.strip() if baseline_report else None
                )

summary = st.session_state.get("evaluation_summary")
if summary:
    report_path = st.session_state.get("evaluation_report_path")
    if report_path:
        st.success(f"Detailed evaluation report saved to `{report_path}`")

    baseline_summary = st.session_state.get("baseline_summary")
    if baseline_summary is not None:
        baseline_metadata = st.session_state.get("baseline_metadata", {})
        st.subheader("Baseline vs current run")
        st.caption(
            f"Baseline: {st.session_state['baseline_report_path']} | "
            f"Collection: {baseline_metadata.get('collection', 'unknown')} | "
            f"K: {baseline_metadata.get('k', 'unknown')} | "
            f"Generation model: {baseline_metadata.get('llm_model', 'unknown')} | "
            f"Embedding model: {baseline_metadata.get('embed_model', 'unknown')}"
        )
        st.caption(
            f"Current: Collection {collection.strip()} | K {int(k)} | "
            f"Generation model {llm_model.strip()} | Embedding model {embed_model.strip()}"
        )
        baseline_dataset = baseline_metadata.get("dataset")
        if isinstance(baseline_dataset, str):
            baseline_dataset_path = os.path.normcase(
                str(Path(baseline_dataset).resolve())
            )
            current_dataset_path = os.path.normcase(
                str(Path(dataset_path.strip()).resolve())
            )
            if baseline_dataset_path != current_dataset_path:
                st.warning(
                    f"Dataset path differs: baseline `{baseline_dataset}`, current `{dataset_path.strip()}`."
                )
        else:
            st.warning(
                "The baseline report does not record its dataset path, so this may not be a like-for-like comparison."
            )
        baseline_k = baseline_metadata.get("k")
        if baseline_k != int(k):
            st.warning(
                f"K differs: baseline {baseline_k if baseline_k is not None else 'unknown'}, current {int(k)}."
            )
        if (
            baseline_metadata.get("embed_model")
            and baseline_metadata.get("embed_model") != embed_model.strip()
        ):
            st.warning(
                "The embedding model changed. Ensure the selected collection was indexed with the current embedding model."
            )
    else:
        st.info(
            "No baseline was selected. Use this run's saved JSON path as the baseline for your next comparison."
        )
        st.subheader("Current run thresholds")

    comparison_rows = []
    for metric_name, current_value in summary.items():
        baseline_value = (
            baseline_summary.get(metric_name)
            if baseline_summary is not None
            else None
        )
        threshold = 3 if metric_name in {"completeness", "coherence"} else 0.6
        delta = (
            current_value - baseline_value
            if isinstance(current_value, (int, float))
            and isinstance(baseline_value, (int, float))
            else None
        )
        if not isinstance(current_value, (int, float)):
            pass_fail = "N/A"
        elif current_value >= threshold:
            pass_fail = "Pass"
        else:
            pass_fail = "Fail"
        row = {"Metric": metric_name}
        if baseline_summary is not None:
            row["Baseline"] = (
                format_score(metric_name, baseline_value)
            )
        row["Current"] = format_score(metric_name, current_value)
        if baseline_summary is not None:
            row["Delta (current - baseline)"] = format_score(
                metric_name, delta, signed=True
            )
        row["Threshold"] = (
            "3" if metric_name in {"completeness", "coherence"} else "0.6"
        )
        row["Pass/Fail"] = pass_fail
        comparison_rows.append(row)

    st.caption("A metric passes when its current score meets or exceeds the threshold.")
    st.table(comparison_rows)

    if baseline_summary is not None:
        with st.expander("Prompt saved in selected baseline report"):
            baseline_prompt_from_report = st.session_state.get("baseline_prompt")
            st.code(
                baseline_prompt_from_report
                if isinstance(baseline_prompt_from_report, str)
                else "Prompt not recorded in this report.",
                language="text",
            )

    st.subheader("Average metrics")
    st.caption("Completeness and coherence are scored from 1 to 5; other scores are generally 0 to 1.")

    metrics = list(summary.items())
    for start in range(0, len(metrics), 3):
        columns = st.columns(3)
        for column, (name, value) in zip(columns, metrics[start : start + 3]):
            if name.startswith(("mrr@", "precision@", "recall@")):
                label = name.upper()
            else:
                label = name.replace("_", " ").title()
            display_value = format_score(name, value)
            column.metric(label, display_value)
