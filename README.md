# Text-to-SQL Analytics Agent with Fine-Tuning & Evals

A deployable Text-to-SQL analytics agent that answers business questions in plain English. The agent retrieves the relevant database schema, generates SQL, validates it against safety rules, executes it in a read-only DuckDB sandbox, repairs failed SQL using database error feedback, and returns both a natural-language answer and the SQL used to produce it.

The project includes the full loop needed to improve a Text-to-SQL system over time: schema retrieval with pgvector, LangGraph orchestration, guardrails, Langfuse-compatible tracing, execution-accuracy evals, DSPy prompt optimization, QLoRA fine-tuning for Qwen2.5 7B, and vLLM serving.

## Why this project exists

Business teams often need answers from data but do not write SQL. A naive “LLM writes SQL” demo is not enough for analytics because it can hallucinate tables, generate unsafe SQL, fail on ambiguous schemas, leak PII, and silently produce wrong numbers. This project focuses on the production problems around Text-to-SQL:

- **Schema grounding:** the model should see only the relevant tables and columns, not guess from memory.
- **Safe execution:** generated SQL must be read-only, allow-listed, row-limited, and time-limited.
- **Self-repair:** when DuckDB returns an error, the agent should use that error to correct the SQL instead of failing immediately.
- **Measurable quality:** accuracy should be measured by executing predicted SQL and comparing result sets with gold SQL, not by eyeballing examples.
- **Cost control:** a fine-tuned open model served on vLLM can be much cheaper per query than a hosted frontier model for a narrow analytics domain.
- **Observability:** every retrieval, generation, validation, execution, retry, token count, and failure should be traceable.

## What it does

Given a question such as:

> What is revenue by month?

The agent:

1. Checks the question for prompt-injection patterns.
2. Retrieves relevant schema tables using vector search.
3. Builds a SQL-generation prompt with schema, rules, and few-shot examples.
4. Generates SQL with either a local mock model, a vLLM-served Qwen2.5 model, or any OpenAI-compatible endpoint.
5. Validates the SQL:
   - only `SELECT` / `WITH ... SELECT`
   - only allow-listed tables
   - no DDL, DML, `COPY`, `ATTACH`, `PRAGMA`, file-reading functions, or multi-statement SQL
   - row limit enforced
   - PII columns detected and masked in output
6. Executes the SQL in a read-only DuckDB sandbox with a timeout.
7. If execution fails, sends the previous SQL and database error back to the model for repair.
8. Returns the answer, SQL, rows, attempts, warnings, token usage, estimated cost, and trace ID.

Example response shape:

```json
{
  "question": "What is revenue by month?",
  "answer": "I found 12 rows. The first result is month=2025-07-01T00:00:00, revenue=...",
  "sql": "SELECT date_trunc('month', order_date) AS month, SUM(total) AS revenue FROM orders WHERE status = 'completed' GROUP BY 1 ORDER BY 1 LIMIT 200",
  "row_count": 12,
  "attempts": 1,
  "status": "success",
  "trace_id": "...",
  "usage": {
    "input_tokens": 420,
    "output_tokens": 38,
    "estimated_cost_usd": 0.000086,
    "model": "mock-text-to-sql"
  }
}
```

## Architecture

```mermaid
flowchart TD
    User[User / API client] --> API[FastAPI API]
    API --> Guard[Prompt-injection guard]
    Guard --> Retrieve[Schema retrieval]
    Retrieve --> PgVector[(PostgreSQL + pgvector)]
    Retrieve --> MemoryIndex[In-memory fallback index]
    Retrieve --> Prompt[Prompt builder + few-shots]
    Prompt --> LLM[Mock LLM or vLLM Qwen2.5 7B]
    LLM --> Validate[SQL validator]
    Validate --> Sandbox[DuckDB read-only sandbox]
    Sandbox -->|error feedback| LLM
    Sandbox --> Answer[Answer formatter]
    Answer --> API
    API --> Trace[Local JSONL traces]
    Trace --> Langfuse[Langfuse optional]
    Eval[Eval harness] --> API
    DSPy[DSPy optimizer] --> Prompt
    SFT[QLoRA fine-tuning] --> LLM
```

### Main components

| Component | Implementation | Purpose |
|---|---|---|
| API | FastAPI | `/ask`, `/schema`, `/sql/validate`, `/evals/run`, `/traces/{id}`, `/metrics` |
| Agent orchestration | LangGraph with sequential fallback | Guard → retrieve → generate → validate → execute → repair → answer |
| Schema retrieval | pgvector or in-memory vector index | Finds relevant tables/columns for the question |
| SQL execution | DuckDB read-only sandbox | Executes generated SQL safely with timeout and row cap |
| Guardrails | sqlglot + custom validation | Allow-listing, read-only enforcement, PII masking, injection filtering |
| LLM serving | vLLM OpenAI-compatible API | Serves base or fine-tuned Qwen2.5 7B |
| Evals | Execution-accuracy harness | Compares predicted result sets with gold SQL result sets |
| Prompt optimization | DSPy script | Compiles better few-shot demos/prompts from dev cases |
| Fine-tuning | QLoRA scripts | Trains Qwen2.5 7B on question-SQL pairs |
| Tracing | Local JSONL + optional Langfuse | Logs steps, tokens, latency, failures, and SQL |

## Demo database

The included demo schema is an e-commerce analytics database:

- `customers` — customer profile, segment, country, email, phone
- `products` — product catalog and category
- `orders` — order date, status, total
- `order_items` — product quantities and unit prices
- `payments` — payment method and amount

The seed script creates deterministic demo data so the API, tests, and evals run without external data.

## Quick start with Docker

Prerequisites:

- Docker
- Docker Compose

Run the API with PostgreSQL + pgvector:

```bash
docker compose up --build
```

Open:

- Web UI: <http://localhost:8000>
- API docs: <http://localhost:8000/docs>
- Health check: <http://localhost:8000/health>

Ask a question:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is revenue by month?"}'
```

By default Docker Compose uses the deterministic mock LLM so the project runs on CPU. To use vLLM with Qwen2.5, see the GPU section below.

## Quick start without Docker

Prerequisites:

- Python 3.11+
- pip

Install and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/seed_demo.py --overwrite
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Then open <http://localhost:8000> or call:

```bash
python scripts/ask.py "Which customers spend the most?"
```

## Run with vLLM and Qwen2.5 7B

The API can call any OpenAI-compatible chat-completions endpoint. For local GPU serving, start vLLM through the Compose GPU profile:

```bash
LLM_PROVIDER=openai_compatible \
LLM_BASE_URL=http://vllm:8000/v1 \
LLM_MODEL=Qwen/Qwen2.5-7B-Instruct \
docker compose --profile gpu up --build
```

Or serve a merged fine-tuned model directly:

```bash
bash finetuning/serve_vllm.sh
```

Then run the API with:

```bash
export LLM_PROVIDER=openai_compatible
export LLM_BASE_URL=http://localhost:8001/v1
export LLM_MODEL=artifacts/qwen2.5-7b-text-to-sql-merged
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API reference

### `GET /health`

Returns service status, LLM provider/model, and schema-index type.

### `GET /schema`

Returns the demo schema catalog, including columns, descriptions, PII flags, and relationships.

### `POST /schema/reindex`

Rebuilds schema embeddings. With pgvector enabled, this upserts table embeddings into PostgreSQL.

### `POST /ask`

Request:

```json
{
  "question": "What are the top products by revenue?",
  "max_retries": 2,
  "include_sql": true
}
```

Response includes the answer, SQL, rows, row count, attempts, status, trace ID, latency, schema tables used, warnings, errors, and token/cost usage.

### `POST /sql/validate`

Validates SQL without executing it.

```bash
curl -X POST http://localhost:8000/sql/validate \
  -H "Content-Type: application/json" \
  -d '{"sql":"SELECT status, COUNT(*) FROM orders GROUP BY status"}'
```

### `POST /evals/run`

Runs an eval dataset and writes reports to `reports/eval_report.json` and `reports/eval_report.md`.

### `GET /traces/{trace_id}`

Returns the step-by-step trace for one request.

### `GET /metrics`

Returns aggregate trace metrics: success rate, average latency, token totals, and estimated cost.

## Evaluation harness

The eval harness measures **execution accuracy**: it executes both the predicted SQL and the gold SQL, normalizes the result sets, and checks whether they match. It also reports SQL validity, average attempts, latency p50/p95, and estimated cost per query.

Run the included domain eval:

```bash
python scripts/run_evals.py \
  --dataset data/evals/domain_questions.jsonl \
  --limit 30
```

Run the BIRD-style subset loader:

```bash
python scripts/run_evals.py \
  --dataset data/evals/bird_subset.jsonl \
  --bird \
  --limit 20
```

The repository includes a small BIRD-style sample for the demo database and a loader for BIRD dev-format files with `question`, `SQL`, and `db_id` fields. For a full BIRD run, download the BIRD dataset separately, map its databases into the sandbox, and point the loader at the dev file. The included domain set is intentionally small enough for CI; expand it to 300 reviewed domain questions for a serious benchmark.

Compare two eval reports, such as a hosted model baseline and a fine-tuned vLLM model:

```bash
python scripts/compare_costs.py reports/baseline_eval.json reports/candidate_eval.json
```

## DSPy prompt optimization

Run prompt/few-shot optimization:

```bash
pip install -r requirements-eval.txt
python scripts/optimize_dspy.py \
  --dataset data/evals/domain_questions.jsonl \
  --limit 30
```

If `dspy-ai` and an OpenAI-compatible LLM endpoint are configured, the script builds a DSPy `Signature`/`Module` and compiles few-shot demonstrations with `BootstrapFewShot`. If DSPy or the LLM endpoint is unavailable, it falls back to an execution-feedback optimizer that saves correct question/SQL pairs as few-shot demos. Both modes write the same artifact:

```text
artifacts/optimized_prompt.json
```

The API loads that artifact automatically when present.

## QLoRA fine-tuning

Prepare 8K question-SQL SFT examples:

```bash
python scripts/prepare_sft_data.py \
  --count 8000 \
  --output data/sft/train.jsonl
```

The default generator creates deterministic synthetic pairs from the demo schema. For production training, replace or augment that file with licensed, reviewed question-SQL pairs from the target domain.

Install GPU dependencies and train:

```bash
pip install -r requirements-gpu.txt
python finetuning/train_qlora.py --config finetuning/config.yaml
```

Merge the adapter:

```bash
python finetuning/merge_adapter.py \
  --base-model Qwen/Qwen2.5-7B-Instruct \
  --adapter artifacts/qwen2.5-7b-text-to-sql-qlora \
  --output artifacts/qwen2.5-7b-text-to-sql-merged
```

Serve the merged model:

```bash
MODEL_PATH=artifacts/qwen2.5-7b-text-to-sql-merged bash finetuning/serve_vllm.sh
```

Then run evals against the fine-tuned endpoint and compare accuracy, latency, and cost with the baseline model.

## Guardrails and safety

Generated SQL is never trusted directly. Before execution, the validator:

- parses SQL with sqlglot when available
- allows only one read-only `SELECT` or `WITH ... SELECT` statement
- rejects DDL/DML and dangerous functions
- allow-lists tables from the schema catalog
- caps `LIMIT` at `MAX_ROWS`
- adds a `LIMIT` when one is missing
- detects PII columns such as `email` and `phone`
- masks PII values in API responses

The DuckDB sandbox opens the database read-only, enforces a timeout, and fetches at most `MAX_ROWS + 1` rows to detect truncation.

Prompt-injection filtering blocks requests that try to override instructions or reveal system/developer prompts.

## Tracing with Langfuse

Tracing works locally by default. Each request writes JSONL events to:

```text
reports/traces/traces.jsonl
```

To forward traces to Langfuse, set:

```bash
export LANGFUSE_PUBLIC_KEY=...
export LANGFUSE_SECRET_KEY=...
export LANGFUSE_HOST=https://cloud.langfuse.com
```

Trace events include schema retrieval, SQL generation, validation, execution, answer formatting, token counts, latency, SQL, and errors.

## Configuration

Copy `.env.example` to `.env` for local overrides.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock` or `openai_compatible` |
| `LLM_BASE_URL` | `http://localhost:8001/v1` | OpenAI-compatible endpoint, usually vLLM |
| `LLM_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Model name sent to the endpoint |
| `DUCKDB_PATH` | `data/demo.duckdb` | Demo analytics database |
| `POSTGRES_DSN` | empty | PostgreSQL DSN for pgvector |
| `USE_PGVECTOR` | `false` | Enable pgvector schema retrieval |
| `EMBEDDING_PROVIDER` | `hashing` | `hashing` or `sentence_transformers` |
| `SCHEMA_TOP_K` | `4` | Number of schema tables retrieved |
| `MAX_RETRIES` | `2` | SQL repair attempts after the first generation |
| `MAX_ROWS` | `200` | Maximum rows returned |
| `QUERY_TIMEOUT_SECONDS` | `10` | DuckDB execution timeout |
| `LANGFUSE_PUBLIC_KEY` | empty | Optional Langfuse tracing |
| `LANGFUSE_SECRET_KEY` | empty | Optional Langfuse tracing |

## Repository structure

```text
.
├── app/
│   ├── agent/              # LangGraph state, nodes, graph, service builder
│   ├── api/                # FastAPI app and web UI
│   ├── core/               # Guardrails and DuckDB sandbox
│   ├── db/                 # Demo database seed
│   ├── eval/               # Execution-accuracy eval harness
│   ├── llm/                # Mock LLM, vLLM/OpenAI-compatible client, prompts
│   ├── observability/      # Local traces and Langfuse forwarding
│   └── schema/             # Schema catalog, embeddings, pgvector index
├── data/
│   ├── evals/              # Domain and BIRD-style eval sets
│   └── sft/                # Sample SFT pairs
├── finetuning/             # QLoRA train/merge/serve scripts
├── k8s/                    # Kubernetes manifests
├── scripts/                # Seed, ask, eval, DSPy, SFT, reindex, cost compare
├── tests/                  # Unit/API/eval tests
├── docker-compose.yml
├── Dockerfile
└── README.md
```

## Testing

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

The tests cover:

- prompt-injection blocking
- SQL allow-listing and forbidden-operation rejection
- `LIMIT` enforcement
- PII masking
- revenue-by-month agent flow
- SQL repair after a DuckDB execution error
- execution-accuracy evals
- FastAPI health and ask endpoints

## Kubernetes deployment

Build and load the image into your cluster, then apply the manifests:

```bash
docker build -t text-to-sql-analytics-agent:latest .
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/secret.example.yaml
kubectl apply -f k8s/postgres.yaml
kubectl apply -f k8s/api.yaml
```

Edit `k8s/secret.example.yaml` before applying it in a real cluster. The API deployment includes readiness/liveness probes, resource requests/limits, and a HorizontalPodAutoscaler.

## How to extend it to a real database

1. Replace `app/schema/catalog.py` with schema metadata generated from your warehouse or database information schema.
2. Point `DuckDBSandbox` at a read-only replica, DuckDB database, or an adapter for your warehouse.
3. Reindex schema embeddings with `python scripts/reindex_schema.py`.
4. Build a reviewed eval set from real analyst questions and gold SQL.
5. Run baseline evals before changing prompts or models.
6. Use DSPy optimization to improve prompts/few-shots.
7. Fine-tune only after the eval set is stable enough to detect regressions.
8. Compare hosted and self-hosted models on execution accuracy, latency, and cost per successful query.

## Limitations

- The included database is a deterministic demo schema, not a production warehouse.
- The mock LLM is intentionally rule-based so CI and CPU demos are reproducible; real accuracy depends on the configured model and eval set.
- The included BIRD-style file is a small format-compatible sample for the demo database. A full BIRD benchmark requires the external BIRD dataset and database mapping.
- The synthetic SFT generator is a starting point. Real fine-tuning should use reviewed, licensed domain pairs and held-out evals.
- PII masking is column-name based in the demo. Production systems should combine catalog-level PII tags, row-level security, and database permissions.
- Cost estimates use configurable token prices. For vLLM, replace them with amortized GPU cost per token or per query for your deployment.

## Roadmap

- Warehouse adapters for Postgres, Snowflake, BigQuery, and DuckDB/MotherDuck
- Schema graph retrieval with foreign-key expansion
- Clarification questions for ambiguous metrics
- Chart generation from result sets
- Human feedback capture for failed SQL
- Regression gates in CI based on execution accuracy and cost
- Multi-database routing and tenant-aware schema isolation

## License

MIT. See `LICENSE`.
