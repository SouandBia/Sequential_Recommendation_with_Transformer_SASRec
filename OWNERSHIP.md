# File Ownership & Workflow Map — Team 39 (Project 8)

Every source code file in this repository includes a mandatory Line-1 owner comment:
- Python: `# Owner: Student A` | `# Owner: Student B` | `# Owner: Shared`
- JS/JSX/CSS: `// Owner: Student B` | `/* Owner: Student B */`

Student A and Student B code are strictly separated into distinct files so both teammates can work, demo, and test in parallel without merge conflicts.

## Ownership Table

| Path | Owner | Responsibility |
| :--- | :--- | :--- |
| `src/config.py`, `src/__init__.py` | Shared | Simple constants (`PAD_ID=0`, `MAX_LEN=100`, `SEED=42`, paths, model defaults) |
| `OWNERSHIP.md`, `requirements.txt`, `.gitignore`, `README.md` | Shared | Repo setup, ownership map, instructions, and measured results documentation |
| `src/dataset.py` | Student B | Parse `ratings.dat` & `movies.dat`, chronological LOO split, save `data/ml1m_processed.pkl` & `data/item2title.json` |
| `src/metrics.py` | Student B | Full-catalog ranking evaluator (`HR@10`, `NDCG@10`) with seen-item and padding masking |
| `src/popularity.py` | Student B | Most-Popular baseline counted strictly on the `train` split |
| `tests/test_metrics.py` | Student B | Unit tests for LOO leakage, seen-item filtering, exact hand-calculated `HR@10`/`NDCG@10` |
| `api/schemas.py`, `api/main.py`, `api/__init__.py` | Student B | FastAPI backend (`GET /api/health`, `GET /api/movies`, `POST /api/recommend`) with mock fallback |
| `web/` | Student B | Vite + React demo UI styled via Stitch MCP (`Academic ML Benchmark Dashboard`) and connected to FastAPI |
| `src/gru4rec.py` | Student A | Simple pure PyTorch GRU4Rec next-item baseline model |
| `src/sasrec.py` | Student A | Simple pure PyTorch SASRec model (right-padding, causal + key-padding masks, attention export) |
| `src/train.py` | Student A | Simple `argparse` CLI (`--model popular|gru4rec|sasrec`) using Full-Catalog Cross-Entropy, val checkpointing, single test run, VRAM/time logging |
| `src/error_analysis.py` | Student A | Evaluate `HR@10`/`NDCG@10` by history-length buckets (short/medium/long) and export 3 failure cases |
| `tests/test_sasrec_mask.py` | Student A | Unit tests for finite loss/grads, zero future leakage, and padding invariance |

---

## How Each Student Runs & Tests Their Own Files

### Student B (Data, Metrics, Popularity, FastAPI, React UI)

```bash
# 1. Run Student B unit tests (no raw data required)
python -m pytest -v tests/test_metrics.py

# 2. Preprocess MovieLens-1M into data/ml1m_processed.pkl and data/item2title.json
python -m src.dataset

# 3. Start FastAPI backend (works with real checkpoints OR mock fallback)
uvicorn api.main:app --reload --port 8000

# 4. Run React frontend demo (in a second terminal)
cd web
npm install
npm run dev
```

### Student A (GRU4Rec, SASRec, Training CLI, Error Analysis)

```bash
# 1. Run Student A unit tests (finite loss/grads, causality, padding invariance)
python -m pytest -v tests/test_sasrec_mask.py

# 2. Evaluate Most-Popular baseline and train GRU4Rec + SASRec (Full-Catalog CE + AMP)
python -m src.train --model popular
python -m src.train --model gru4rec
python -m src.train --model sasrec

# 3. Run history-length bucket evaluation and export 3 failure cases
python -m src.error_analysis
```

### Both Students (Full Verification)

```bash
python -m pytest -v
```
