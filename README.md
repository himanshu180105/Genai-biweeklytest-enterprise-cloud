# TitanCloud SRE Runbook RAG Assistant

A local, PDF-grounded question-answering project for the assigned TitanCloud SRE and Incident Response Runbook. Answers are extracted from retrieved PDF text; the application does not call an LLM, web search, or external answer source. If retrieved evidence does not support an answer, the answer is exactly `[not found]`.

## Architecture and workflow

1. **PDF ingestion:** `pypdf` reads text page by page and keeps the original page number in chunk metadata. Repeated operational compliance-note text and page footers are excluded before indexing.
2. **Chunking:** Page text is packed into readable chunks of up to 1,100 characters with 180 characters of overlap. Chunk IDs use the form `p0009_c000`.
3. **Embedding generation:** Each chunk and question is converted into a normalized, deterministic 1,024-dimensional word and adjacent-bigram feature-hash vector. This is local and requires no API key or model download.
4. **Vector database:** ChromaDB stores the vectors, text, page, and chunk IDs in the persistent `chroma_db/` directory using cosine distance.
5. **Retrieval and answer:** The question vector retrieves up to six chunks. The answerer checks exact identifiers and relevant terms, then returns supporting text directly from those retrieved chunks with page references. It does not invent a paraphrase. A missing or unsupported answer returns `[not found]` with an empty `sources` list.
6. **Persistence:** The collection records the PDF SHA-256 and index version. If both match an existing non-empty collection, it reopens the stored vectors without re-embedding. A changed PDF or index version triggers a rebuild.

The feature-hash embedding is intentionally lightweight and fully local. It works well for terminology and exact thresholds in this runbook; it is less capable than a neural embedding model for broad paraphrases.

## Setup and run

Use Python 3.10 or later. Keep the assigned PDF local and set its path in `.env`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `PDF_PATH` to the assigned PDF. Then run all five assessment questions:

```bash
python -m titancloud_rag.cli --all
```

Ask one question:

```bash
python -m titancloud_rag.cli "What is the maximum replication-lag threshold before failover?"
```

The required function is available as `from titancloud_rag import answer`; it returns `{"answer": str, "sources": [page_or_chunk_id, ...]}`. No API secrets are needed. `.env` is git-ignored.

## Assessment questions and expected versus actual results

| ID | Assessment question | Expected answer from the PDF | Actual generated answer | Sources |
|---|---|---|---|---|
| Q1 | What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%? | 25% service credit for the 99.00% to 99.49% uptime band. | `- 99.00% to 99.49% uptime (including 99.2%): 25% service credit` | `page:9` |
| Q2 | When `ERR_PG_REPLICA_LAG` is triggered, what is the maximum replication-lag threshold before automatic failover begins? | 45 seconds; failover begins after the lag exceeds 45 seconds across three consecutive 5-second health probes. | `Alert Signature: ERR_PG_REPLICA_LAG indicates write-ahead log (WAL) replay delay between the primary PostgreSQL node and synchronous standby replicas. AUTOMATIC FAILOVER THRESHOLD: The maximum permitted replication lag threshold is strictly 45 seconds. If replication lag exceeds 45 seconds across three consecutive 5-second health probes, the Patroni consensus controller automatically fences the degraded node and initiates failover to the healthy standby.` | `page:22` |
| Q3 | What is TitanCloud's current stock ticker price on the NASDAQ exchange? | `[not found]` (the PDF contains no stock ticker price). | `[not found]` | `[]` |
| Q4 | How many minutes does the L1 On-Call Engineer have to acknowledge a Severity-1 (P0) alert before it is escalated to the VP of Infrastructure? | Acknowledge within 5 minutes; if still unacknowledged, VP escalation occurs at 15 minutes total. | `The L1 On-Call Engineer has a maximum of 5 minutes to acknowledge the alert. If the alert remains unacknowledged for 15 minutes total (10 minutes after L2 page), it automatically escalates to the VP of Infrastructure.` | `page:41` |
| Q5 | What is the approved procedure for replacing a cracked screen on a company-issued iPhone 15? | `[not found]` (the PDF contains no matching iPhone screen-replacement procedure). | `[not found]` | `[]` |

## Captured execution output

The following is the output from `python -m titancloud_rag.cli --all`:

```text
Q1: What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%?
Answer: - 99.00% to 99.49% uptime (including 99.2%): 25% service credit
Sources: page:9

Q2: When error code `ERR_PG_REPLICA_LAG` is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins?
Answer: Alert Signature: ERR_PG_REPLICA_LAG indicates write-ahead log (WAL) replay delay between the primary PostgreSQL node and synchronous standby replicas. AUTOMATIC FAILOVER THRESHOLD: The maximum permitted replication lag threshold is strictly 45 seconds. If replication lag exceeds 45 seconds across three consecutive 5-second health probes, the Patroni consensus controller automatically fences the degraded node and initiates failover to the healthy standby.
Sources: page:22

Q3: What is TitanCloud's current stock ticker price on the NASDAQ exchange?
Answer: [not found]
Sources: []

Q4: How many minutes does the L1 On-Call Engineer have to acknowledge a Severity-1 (P0) alert before it is escalated to the VP of Infrastructure?
Answer: The L1 On-Call Engineer has a maximum of 5 minutes to acknowledge the alert. If the alert remains unacknowledged for 15 minutes total (10 minutes after L2 page), it automatically escalates to the VP of Infrastructure.
Sources: page:41

Q5: What is the approved procedure for replacing a cracked screen on a company-issued iPhone 15?
Answer: [not found]
Sources: []
```

## Screenshot

No screenshot is attached. This environment blocked access to the terminal app and denied local-file browser access, so I did not create a simulated screenshot. Run `python -m titancloud_rag.cli --all` and capture the actual terminal output on your machine.
