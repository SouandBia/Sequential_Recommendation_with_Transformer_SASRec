# Next-movie prediction on MovieLens-1M

**Team 39 · Project 8.** Given a user's movies in rating-time order, can a recommender place the next rated movie among ten suggestions? This PyTorch project compares a causal self-attention model (SASRec) with GRU4Rec and a training-frequency baseline. **GRU4Rec led the recorded 30-epoch comparison** with 0.225828 test HR@10 and 0.128216 test NDCG@10.

[GitHub repository](https://github.com/SouandBia/Sequential_Recommendation_with_Transformer_SASRec) · [Source ZIP with demo checkpoints](https://github.com/SouandBia/Sequential_Recommendation_with_Transformer_SASRec/blob/main/submission/Team39_Project8_Source.zip) · [Project report (PDF)](report/Team39_Project8_Report.pdf) · [Editable report](report/Team39_Project8_Report.docx) · [Five-slide presentation](report/Team39_Project8_Presentation.pptx) · [Team contributions](OWNERSHIP.md)

## Project workflow

The project has an offline experiment workflow and an online demo workflow. Start with [Setup](#setup), then follow the stages below. All Python commands run from the repository root.

### Training and evaluation

```mermaid
flowchart TD
    A["MovieLens ratings.dat + movies.dat"] --> B["src/dataset.py: sort events, map IDs, split histories"]
    B --> C["data/ml1m_processed.pkl"]
    B --> D["data/item2title.json: movie catalog"]
    C --> E["src/train.py: fit Most-Popular"]
    C --> F["src/train.py: train GRU4Rec or SASRec"]
    F --> G["src/metrics.py: validate after each epoch"]
    G --> H["Save best validation NDCG@10 checkpoint"]
    H --> I["Reload selected weights and evaluate test split"]
    E --> J["results/: aggregate validation and test metrics"]
    I --> J
    C --> K["src/error_analysis.py: rescore test users"]
    H --> K
    K --> L["History-length metrics + selected failure cases"]
```

| Stage | Command or entry point | What happens and what it produces |
| --- | --- | --- |
| 1. Prepare raw data | Download and extract MovieLens-1M as described in [Data and chronological split](#data-and-chronological-split) | Put `ratings.dat` and `movies.dat` in `data/ml-1m/`. |
| 2. Preprocess | `python -m src.dataset` | Sort each user's interactions, map movie IDs, reserve `0` for padding, and create chronological train/validation/test splits. Save `data/ml1m_processed.pkl` and `data/item2title.json`. |
| 3. Fit the frequency baseline | `python -m src.train --model popular` | Count training interactions, evaluate validation and test rankings, and update the `popular` row in both result CSVs. No checkpoint is needed. |
| 4. Train GRU4Rec | `python -m src.train --model gru4rec` | Learn shifted next-item pairs, select weights using validation NDCG@10, then evaluate the test split. Save `checkpoints/gru4rec_best.pt` and update both result CSVs. |
| 5. Train SASRec | `python -m src.train --model sasrec` | Follow the same selection and evaluation procedure using causal self-attention. Save `checkpoints/sasrec_best.pt` and update `results/final_results.csv`. |
| 6. Analyze errors | `python -m src.error_analysis` | Load the processed data and available checkpoints, group test users by history length, and write `results/error_analysis_buckets.csv` and `results/failure_cases.json`. Missing neural checkpoints are skipped. |
| 7. Inspect outputs | Open `results/` | Compare HR@10, NDCG@10, selected epochs, runtime and memory; inspect the exported failure examples. |

`src/metrics.py` supplies the shared evaluation rules: score the full catalog, mask padding and previously seen movies, keep the held-out target eligible, then compute HR@10 and NDCG@10. Validation chooses the neural checkpoint; the test split is evaluated after that selection. Error analysis is a separate rescore of the saved models.

Runtime paths and defaults come from [src/config.py](src/config.py). Training flags such as `--epochs`, `--batch_size`, `--max_len` and `--device` override the corresponding training defaults; use `python -m src.train --help` to list them. `configs/default.json` records the original design settings and is not loaded by the current Python entry points.

### Live recommendation demo

```mermaid
flowchart TD
    A["Start FastAPI: api/main.py"] --> B["Load catalog and neural checkpoints; fit popularity from train data"]
    B --> C["React dashboard checks GET /api/health"]
    C --> D["Search movies: GET /api/movies"]
    D --> E["Build an ordered movie history"]
    E --> F["POST /api/recommend with history_ids and top_k"]
    F --> G["Score with SASRec, GRU4Rec and Most-Popular"]
    G --> H["Exclude padding and seen movies; select top K"]
    H --> I["Return titles, scores, latency and SASRec attention"]
    I --> J["Display three recommendation lists"]
```

Follow [Run the instructor demo](#run-the-instructor-demo) to start the API and Vite in separate terminals. During development, `web/vite.config.js` forwards `/api` requests to `http://127.0.0.1:8000`.

The UI sends **internal item IDs in history order**, oldest to newest. Neural inference uses the most recent events up to the checkpoint's sequence limit and right-pads shorter inputs. The API excludes movies from the full submitted history when ranking. Unlike offline evaluation, a demo request has no held-out target to restore or score, so it returns recommendations rather than HR/NDCG metrics.

Resources are loaded once at API startup. Missing catalog data triggers a sample catalog; missing models trigger labeled mock recommendations for those models. Check `/api/health` to confirm live resources, and restart the API after creating or replacing artifacts.

## Folder structure

The tree shows the implemented layout and the main runtime artifacts. Raw data, processed data and neural checkpoints are ignored by Git and may be absent in a fresh checkout. Environment folders, caches, `node_modules/` and build outputs are omitted.

```text
Sequential_Recommendation_with_Transformer_SASRec/
|-- README.md                         # Setup, workflow, results and demo guide
|-- requirements.txt                  # Python dependencies
|-- pyproject.toml                    # Project metadata and pytest settings
|-- .gitignore                        # Data, checkpoint and build exclusions
|-- CONTRACT.md                       # Original technical contract
|-- OWNERSHIP.md                      # Team responsibilities
|-- Team39_Project8_SASRec_Execution_Plan_Tieng_Viet.docx
|-- configs/
|   `-- default.json                  # Design reference; not runtime config
|-- data/
|   |-- README.md                     # Data directory notes
|   |-- ml-1m/
|   |   |-- ratings.dat               # Downloaded rating interactions
|   |   `-- movies.dat                # Downloaded movie metadata
|   |-- ml1m_processed.pkl            # Generated splits, mappings and metadata
|   `-- item2title.json               # Generated catalog for the API
|-- src/
|   |-- __init__.py                   # Python package marker
|   |-- config.py                     # Runtime paths and default hyperparameters
|   |-- dataset.py                    # Preprocessing and chronological splitting
|   |-- popularity.py                 # Training-frequency baseline
|   |-- gru4rec.py                    # Recurrent next-item model
|   |-- sasrec.py                     # Causal self-attention next-item model
|   |-- train.py                      # Training, validation, selection and test run
|   |-- metrics.py                    # Ranking masks, HR@K and NDCG@K
|   |-- error_analysis.py             # History-length groups and failure examples
|   `-- README.md                     # Original architecture proposal
|-- checkpoints/
|   |-- gru4rec_best.pt               # Generated or restored neural weights/config
|   `-- sasrec_best.pt                # Generated or restored neural weights/config
|-- results/
|   |-- baselines.csv                 # Most-Popular and GRU4Rec measurements
|   |-- final_results.csv             # All three models' measurements
|   |-- error_analysis_buckets.csv    # Metrics grouped by history length
|   `-- failure_cases.json            # Selected test misses with movie metadata
|-- api/
|   |-- __init__.py                   # Python package marker
|   |-- main.py                       # Resource loading, search and recommendations
|   |-- schemas.py                    # Pydantic request/response definitions
|   `-- README.md                     # API notes
|-- web/
|   |-- package.json                  # React/Vite dependencies and npm scripts
|   |-- package-lock.json            # Frontend dependency lockfile
|   |-- vite.config.js               # Development server and API proxy
|   |-- index.html                   # Browser entry page
|   |-- README.md                    # Frontend notes
|   `-- src/
|       |-- main.jsx                 # Mount the React application
|       |-- App.jsx                  # Search, history state and API requests
|       |-- styles.css               # Dashboard styling
|       `-- components/
|           |-- WatchHistoryPanel.jsx    # History controls and attention display
|           `-- ModelComparisonGrid.jsx  # Three models' ranked recommendations
|-- tests/
|   |-- test_metrics.py              # Splits, ranking metrics and seen-item masking
|   |-- test_sasrec_mask.py           # Causality, padding and neural model checks
|   `-- README.md                    # Test notes
|-- report/
|   |-- outline.md                   # Report outline
|   |-- Team39_Project8_Report.docx   # Editable report
|   |-- Team39_Project8_Report.pdf    # Submitted report
|   `-- Team39_Project8_Presentation.pptx
`-- submission/
    `-- Team39_Project8_Source.zip    # Packaged source with demo checkpoints
```

For a first code walkthrough, read `src/config.py` → `src/dataset.py` → `src/metrics.py` → the three model files → `src/train.py` → `src/error_analysis.py`. Then follow `api/schemas.py` → `api/main.py` → `web/src/App.jsx` to trace the demo from request to screen. The `src/README.md` proposal describes a planned modular layout; the tree above reflects the current implementation.

## Setup

Run commands from the project root, the folder containing `requirements.txt`. Use Python 3.12 and Node.js 18+ for the React dashboard. The verified Windows environment used Python 3.12.10, PyTorch 2.5.1+cu121, Node.js 24.15.0 and npm 11.12.1.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If the Windows launcher is unavailable, run the installed Python 3.12 executable with `-m venv .venv`. On macOS or Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate`. In a PowerShell session that restricts activation, use `.\.venv\Scripts\python.exe` for the Python commands below.

Install PyTorch first. On Windows or Linux with a compatible NVIDIA driver, use the CUDA build from the recorded run. [PyTorch 2.5.1 install commands](https://pytorch.org/get-started/previous-versions/#v251)

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

For CPU on Windows or Linux, use the same command with `https://download.pytorch.org/whl/cpu`. On macOS, use `python -m pip install torch==2.5.1`. Then install the remaining dependencies, run the tests and use the frontend lockfile.

```bash
python -m pip install -r requirements.txt
python -m pytest -q -p no:cacheprovider
cd web
npm ci
cd ..
```

The verification environment also had NumPy 2.5.4, pandas 3.0.5, FastAPI 0.141.0, Uvicorn 0.52.0, Pydantic 2.13.4, pytest 9.1.1 and tqdm 4.69.0. In PowerShell, `npm.cmd` works when script policy prevents use of `npm`.

## Data and chronological split

1. Download the 1M release from the [official MovieLens-1M page](https://grouplens.org/datasets/movielens/1m/). The [GroupLens archive](https://files.grouplens.org/datasets/movielens/ml-1m.zip) contains `ml-1m/ratings.dat` and `ml-1m/movies.dat`. Extract those two files under `data/ml-1m/` so that `data/ml-1m/ratings.dat` exists.
2. Run `python -m src.dataset`. It creates `data/ml1m_processed.pkl` for training and popularity, and `data/item2title.json` for catalog search. The source ZIP omits the raw data and these generated files.
3. Check the preprocessing summary for **6,040 users and 3,706 rated movies**. Each of the 1,000,209 ratings counts as an interaction, including low ratings. The target is the next **rated** movie. Rating time is a proxy for viewing order.

Preprocessing keeps users with at least five events, sorts each user's rows by timestamp and breaks equal timestamps by original file order. Sorted raw movie IDs map to internal IDs 1 through 3,706. ID 0 denotes padding. User IDs in the exported failure cases are zero-based internal IDs.

| Split | Input available to the model | Target or use | Events |
| --- | --- | --- | ---: |
| Training | First through third-to-last event | Learn shifted next-item pairs within each training history | 988,129 |
| Validation | Training history | Penultimate event, one per user | 6,040 |
| Test | Training history plus the validation movie | Last event, one per user | 6,040 |

Both neural models train on one suffix per user each epoch. Taking the last 101 training events gives up to 100 shifted input/target pairs, with right-padding for shorter histories. Most-Popular counts every event in the training split.

## Reproduce the recorded experiment

```bash
python -m src.train --model popular
python -m src.train --model gru4rec
python -m src.train --model sasrec
python -m src.error_analysis
```

The neural defaults are seed 42, window 100, embedding width 64, dropout 0.2, batch size 128, Adam at 0.001, full-catalog cross-entropy, and 30 epochs. GRU4Rec uses one 64-unit GRU. SASRec uses two causal blocks and two attention heads. CUDA enables automatic mixed precision. Pass `--device cpu` to either neural training command for a CPU run. Hardware, arithmetic precision and nondeterministic kernels can affect individual ranks.

The trainer evaluates validation NDCG@10 after each epoch and saves a checkpoint only on a **strict improvement**, retaining the earlier epoch on a tie. It reloads the selected weights for one final test evaluation per training run. Model training writes `checkpoints/gru4rec_best.pt` and `checkpoints/sasrec_best.pt`. Popularity requires the processed training histories and fits at API startup. Re-running training replaces the corresponding local checkpoint and result row. Use a second extraction to compare a fresh run with the submitted artifacts.

**Ranking rule.** Each user has one relevant target. Evaluation scores the full 3,706-title catalog, removes padding and all items in that user's full evaluation history, and keeps the held-out target eligible even if it was seen before. There is no sampled set of negatives. Both neural models read the most recent 100 events, while the exclusion uses the entire prefix. The evaluator uses PyTorch top-k and discards masked entries. Equal scores can make the returned order device-dependent.

**HR@10** is the fraction of users whose target appears at ranks 1–10. **NDCG@10** gives such a hit weight `1 / log2(rank + 1)`, gives zero for a miss, and averages over users. A hit in position 1 and a hit in position 10 each count once toward HR. They contribute 1.000 and 0.289 respectively toward NDCG.

## Results

Recorded on an NVIDIA GeForce RTX 4060 Laptop GPU using the defaults above. Times are seconds. For the neural models the timer covers training and validation, and peak memory is allocated CUDA memory in MiB. The popularity timer covers fitting and evaluation. [Recorded results](results/final_results.csv) · [Baseline rows](results/baselines.csv)

| Model | Val HR@10 | Val NDCG@10 | Test HR@10 | Test NDCG@10 | Best epoch | Time (s) | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Most-Popular | 0.042715 | 0.020598 | 0.036921 | 0.018033 | — | 8.13 | 0.00 |
| GRU4Rec | 0.241391 | 0.135142 | **0.225828** | **0.128216** | 30 | 172.56 | 581.12 |
| SASRec | 0.222185 | 0.125448 | 0.209768 | 0.120903 | 30 | 168.99 | 641.84 |

GRU4Rec placed the target in the top ten for **1,364 of 6,040** test users, SASRec for **1,267**, and Most-Popular for **223**. GRU4Rec's lead over SASRec was 97 hits, or 1.61 percentage points of HR@10. Both neural models selected epoch 30, so this experiment does not establish what happens under a longer training budget.

**Reproduction check.** All 10 unit tests passed. In a separate project directory, preprocessing the official input files and retraining both neural models for 30 epochs reproduced all 12 validation and test metrics to six decimal places. The regenerated history-length CSV and failure-case JSON matched the submitted files byte for byte. Rescoring the original checkpoints also matched the aggregate table.

## Error analysis

Test users are grouped by the length of their full history before the final target. Each pair below is HR@10 / NDCG@10. The error script rescores checkpoints without autocast, while the main CUDA evaluator uses autocast. A score near the cutoff can change rank between these passes. [History-length results](results/error_analysis_buckets.csv) · [Three selected failures](results/failure_cases.json)

| Test history | Users | Most-Popular | GRU4Rec | SASRec |
| --- | ---: | ---: | ---: | ---: |
| Short, under 20 | 86 | 0.0116 / 0.0041 | 0.3256 / 0.1938 | 0.3023 / 0.1910 |
| Medium, 20–100 | 3,068 | 0.0359 / 0.0172 | 0.2709 / 0.1574 | 0.2585 / 0.1502 |
| Long, over 100 | 2,886 | 0.0388 / 0.0193 | 0.1746 / 0.0950 | 0.1549 / 0.0874 |

The two sequence models have lower hit rates in the long-history group. A 100-event window may discard useful older preferences, but group membership also changes which people and titles are evaluated. The shortest group has only 86 users.

- **User 159, 19 prior ratings.** The held-out title was *What Lies Beneath (2000)*. SASRec's first five suggestions were all 2000 releases, beginning with *The Perfect Storm*. All three models missed the target. A shared release year may help explain the alternatives.
- **User 4, 197 prior ratings.** *Natural Born Killers* shares no listed genre with the last three history titles. SASRec ranked *Phenomenon* first and missed the target. Recent genre patterns are one possible explanation.
- **User 16, 210 prior ratings.** SASRec ranked *Fargo*, *Double Indemnity*, and *Rear Window* first through third. It missed *Mulholland Falls*, while GRU4Rec placed it eighth when the submitted checkpoints were rescored. The exported JSON shows ranks one through five. This case illustrates how plausible same-genre suggestions can still miss the exact title.

## Run the instructor demo

From the **source ZIP**, extract the project and follow Setup and Data above. The ZIP includes the two original neural checkpoints so the recorded walkthrough can be replayed after preprocessing. From a **clean Git checkout** without the ignored weights, either copy the two `.pt` files from `submission/Team39_Project8_Source.zip` into `checkpoints/`, or train GRU4Rec and SASRec with the commands above. Start the API after the artifacts are in place.

Terminal 1, from the project root with the Python environment active:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Terminal 2, from the project root:

```bash
cd web
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open [the dashboard](http://127.0.0.1:5173). Look for **Live Checkpoints (3,706 movies)**. The [API health response](http://127.0.0.1:8000/api/health) should show `catalog_is_mock: false` and all three flags under `models_loaded` set to `true`. A fallback label means a required artifact is missing. Restore it and restart the API.

Search for and add **Toy Story (1995)**, **Aladdin (1992)**, then **Lion King, The (1994)**. Click **Get Recommendations**. The React page submitted internal IDs `[1, 575, 355]` at cutoff 10. Each column below was read from the browser and matched its API response. All ten entries within each column were distinct and excluded the three input IDs.

| Rank | SASRec | GRU4Rec | Most-Popular |
| ---: | --- | --- | --- |
| 1 | Star Wars: Episode VI - Return of the Jedi (1983) | Beauty and the Beast (1991) | American Beauty (1999) |
| 2 | Back to the Future (1985) | Bug's Life, A (1998) | Star Wars: Episode V - The Empire Strikes Back (1980) |
| 3 | Forrest Gump (1994) | Mulan (1998) | Star Wars: Episode IV - A New Hope (1977) |
| 4 | Breakfast Club, The (1985) | Antz (1998) | Star Wars: Episode VI - Return of the Jedi (1983) |
| 5 | Schindler's List (1993) | Tarzan (1999) | Jurassic Park (1993) |
| 6 | One Flew Over the Cuckoo's Nest (1975) | Jungle Book, The (1967) | Terminator 2: Judgment Day (1991) |
| 7 | Star Wars: Episode IV - A New Hope (1977) | Lady and the Tramp (1955) | Saving Private Ryan (1998) |
| 8 | Jurassic Park (1993) | Little Mermaid, The (1989) | Back to the Future (1985) |
| 9 | Princess Bride, The (1987) | Babe (1995) | Matrix, The (1999) |
| 10 | E.T. the Extra-Terrestrial (1982) | Toy Story 2 (1999) | Silence of the Lambs, The (1991) |

## Where to read the code

| Path | Responsibility |
| --- | --- |
| `src/config.py`, `src/dataset.py` | Paths, model defaults, ID mapping and chronological splits |
| `src/sasrec.py`, `src/gru4rec.py`, `src/popularity.py` | Model scores from a history or training counts |
| `src/train.py`, `src/metrics.py` | Shifted training examples, checkpoint selection, full-catalog ranking and metrics |
| `src/error_analysis.py`, `results/` | History-length groups, selected misses and recorded measurements |
| `api/`, `web/src/` | Startup, catalog search, inference, history controls and three ranked lists |
| `tests/` | Split, metrics, seen-item masking, padding, gradients, causality and recurrent-model checks |

The [execution plan](Team39_Project8_SASRec_Execution_Plan_Tieng_Viet.docx) and [original technical contract](CONTRACT.md) document the starter design. The file map above identifies the implemented modules. Runtime defaults come from [src/config.py](src/config.py).

## References

- GroupLens Research. *MovieLens 1M Dataset*. [Dataset and download](https://grouplens.org/datasets/movielens/1m/)
- Harper, F. M., and Konstan, J. A. (2015). *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems. [Article](https://doi.org/10.1145/2827872)
- Hidasi, B., Karatzoglou, A., Baltrunas, L., and Tikk, D. (2016). *Session-based Recommendations with Recurrent Neural Networks*. ICLR. [Paper](https://arxiv.org/abs/1511.06939)
- Kang, W.-C., and McAuley, J. (2018). *Self-Attentive Sequential Recommendation*. IEEE ICDM. [Paper](https://arxiv.org/abs/1808.09781)
