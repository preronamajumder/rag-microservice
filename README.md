# PDF RAG with Ollama + Qdrant + LangChain
This is a POC
## How it works

- **ingest.py** — Run once (on your host, with Python) per PDF. Loads it
  with LangChain's `PyPDFLoader`, splits it into overlapping chunks with
  `RecursiveCharacterTextSplitter`, embeds each chunk with a local Ollama
  embedding model, and writes the vectors into a Qdrant collection.
- **query.py** — A CLI for retrieving relevant chunks from Qdrant and
  answering questions with Ollama.
- **streamlit_app.py** — A simple browser UI for asking questions and
  viewing answers from the RAG pipeline.
- **app.py** — An optional FastAPI query service. It is not started by
  the default Docker Compose setup.

## 1. Install Ollama and pull models (on your host machine — not in Docker)

Go to https://ollama.com/download and download ollama 

Pull embdding and chat model:

```bash
ollama pull nomic-embed-text   # embedding model
ollama pull llama3.1           # chat model (swap for any model you have)
```

Ollama needs to be running (check the tray icon / run `ollama --version`).

## 2. Run Qdrant

Start only the Qdrant container:

```bash
docker compose up -d qdrant
```

Qdrant is available at `http://localhost:6333`. Data is stored in the
`qdrant_storage` Docker volume.

Check Qdrant's status:
```bash
docker compose ps
```

Stop Qdrant:
```bash
docker compose down
```
The volume is retained when you stop Qdrant. To remove it too, use
`docker compose down -v`.

## 3. Create a Python Virtual Environment

Create a virtual environment within this workspace:
```bash
python -m venv local-rag
```
Activate the virtual environment:
```bash
./local-rag/Scripts/activate
```
Then install requirements:
```bash
pip install -r requirements.txt
```

## 4. Ingest your book

Run the ingest command to index and embed the document in Qdrant.

Qdrant container needs to be up for this step. 
```bash
python ingest.py path/to/book.pdf --collection book_rag --qdrant-url http://localhost:6333
```
The collection remains in the Docker volume when Qdrant is stopped. If you
re-ingest into the same collection, chunks are appended rather than replaced.
After a successful ingestion, the script writes a JSONL manifest in the
current directory named `<pdf-name>_<collection>_chunks.jsonl`. Each line
contains the chunk ID, source, page, and text. Use `--manifest path/to/file.jsonl`
to choose a different file, or pass a directory such as `--manifest data` to
write the default-named manifest there. To prepare `relevant_context_ids`,
inspect the manifest and copy the `chunk_id` for each chunk that actually
supports the question's reference answer.

If the PDF is already indexed and you only need to regenerate the manifest,
use `--manifest-only` to avoid adding duplicate points to Qdrant:

```bash
python ingest.py path/to/book.pdf --collection book_rag --manifest data --manifest-only
```

## 5. Query from the command line

Run the query script on your host:

```bash
python query.py "What does the author say about X in chapter 2?" --collection book_rag
```

Or start interactive mode:
```bash
python query.py --collection book_rag
```

To use a custom prompt, save it as a UTF-8 text file containing both
`{context}` and `{question}`, then pass its path:

```powershell
python query.py --prompt-file .\prompts\my_prompt.txt --collection book_rag
```

The standalone `rerank.py` script reuses the query-building functions from
`query.py`, retrieves a larger candidate set from Qdrant, reranks it, then
generates an answer from the top reranked chunks. It does not modify or
integrate reranking into `query.py`:

```powershell
python rerank.py "What does the author say about X?" --collection book_rag --candidate-k 20 --k 5
```

Omit the question for interactive mode. The script prints the answer and
reranked chunk IDs, pages, and scores. The first use downloads the default
cross-encoder model; install the added `sentence-transformers` requirement
first.

The reranking function can also be imported separately; it returns
`(document, score)` pairs in descending relevance order:

```python
from rerank import rerank_documents

ranked = rerank_documents(question, candidate_docs, top_k=5)
```

The API service is not needed for this workflow.

## 6. Ask questions with Streamlit

With Qdrant running, your PDF ingested, and Ollama running, start the UI:

```powershell
python -m streamlit run .\streamlit_app.py
```

Open the local URL printed by Streamlit, enter a question, and select **Ask**.
The UI uses the `book_rag` collection by default and shows the generated answer.

To use a different collection or model, set these environment variables before
starting Streamlit: `DEFAULT_COLLECTION`, `QDRANT_URL`, `OLLAMA_URL`,
`EMBED_MODEL`, and `LLM_MODEL`.

## 7. Evaluate with Ragas

Make sure Qdrant is running, the PDF is ingested into the collection you
want to evaluate, and Ollama is running with the embedding and chat models
available. Install the project requirements if you have not already:

```bash
pip install -r requirements.txt
```

You can run evaluation in the Streamlit UI: open the **Evaluate** page from
the sidebar, enter the golden dataset path and collection, choose K, then
edit the generation prompt and select the generation and embedding models
before choosing **Evaluate**. The **Baseline prompt** block displays
`data/prompt.txt`, which is also the starting value in the editable prompt
field. The page displays average metrics and saves a detailed JSON report as
`evaluation/evaluation_results_<UTC-timestamp>.json`. The report records the
prompt and model settings.
The prompt is saved at the top level as `prompt_template`.

To compare a candidate run with a baseline, run the baseline first. Copy its
saved report path into **Baseline report JSON path** on the next run. Streamlit
will show the baseline score, candidate score, and their difference for each
metric. Keep the dataset and K the same for a like-for-like comparison.
Embedding models must be evaluated against collections indexed with their
matching embedding model; use a separate collection when testing a different
embedding model. The results table also shows threshold and pass/fail columns:
0.6 for metrics on a 0-1 scale, and 3 for completeness and coherence (1-5
ratings). A metric passes when its score meets or exceeds its threshold.

The evaluator accepts either a JSON array (`.json`) or JSON Lines (`.jsonl`)
golden dataset. Each record must include a question and reference answer;
include `relevant_context_ids` for exact MRR, Precision@K, and Recall@K:

```json
[
  {
    "question": "Your evaluation question",
    "reference": "The verified reference answer",
    "relevant_context_ids": ["chunk-id-from-qdrant"]
  }
]
```

Run the evaluator using your existing golden dataset and the collection
containing the same indexed PDF:

```bash
python evaluate_rag.py --dataset path/to/golden_dataset.json --collection book_rag --k 4
```

For a JSON Lines dataset, pass its `.jsonl` path instead. The `--k` value
sets the cutoff for MRR@K, Precision@K, and Recall@K. The evaluator prints
average scores and saves a readable JSON report as
`evaluation_results_<UTC-timestamp>.json`. Pass `--output custom-name.json` to
choose a specific output path.
The report includes the generated answer, reference answer, retrieved chunks
with IDs and ranks, retrieval-metric inputs and calculations, answer-quality
scores, and dataset/model settings. Ragas metrics expose their final scores,
not a detailed internal reasoning trace.
Records without `relevant_context_ids` still receive answer-quality scores,
but their exact retrieval metrics are omitted.

## Notes

- The embedding model used at query time **must match** the one used at
  ingest time, or similarity scores will be meaningless.
- If you re-ingest the same PDF into the same collection, chunks are
  appended, not replaced — delete the Qdrant collection first if you want
  a clean rebuild.
- For ID-based retrieval metrics, the Qdrant collection needs chunks
  ingested with `chunk_id` metadata. If the collection predates that
  metadata, ingest into a new collection and use that collection for
  evaluation.
- Use `--llm-model` with `query.py` or `evaluate_rag.py` to select a chat
  model installed in Ollama. `evaluate_rag.py` also accepts `--judge-model`
  to choose the Ollama model used for Ragas scoring.

