# ArgRewrite-v2 Fidelity Measurement + Judge Calibration PoC

Proof-of-concept pipeline that measures how human essay revisions shift along four axes (semantic, lexical, grammatical, affective), builds empirical reference distributions, and evaluates whether an LLM-as-judge can predict those shifts from the original draft alone.

Based on the measurement framework from Abdulhai et al. 2026, "How LLMs Distort Our Written Language."

## Setup

### 1. Clone the ArgRewrite dataset

```bash
cd data/
git clone https://github.com/omidkashefi/ArgRewrite.git ArgRewrite-main
```

Or download and extract the zip from GitHub.

### 2. Download the NRC Emotion Lexicon

Place the word-level NRC lexicon at `data/nrc_lexicon.txt`. One source:

```bash
curl -L -o data/nrc_lexicon.txt \
  "https://raw.githubusercontent.com/dinbav/LeXmo/master/NRC-Emotion-Lexicon-Wordlevel-v0.92.txt"
```

### 3. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 4. Set your API key

Create a `.env` file:

```
ANTHROPIC_API_KEY=sk-ant-...
```

## Running the pipeline

Run scripts in order from the project root:

```bash
# 1. Verify data loading (no GPU/API needed)
python scripts/01_load_and_inspect.py

# 2. Compute ground-truth fidelity vectors (~40s on M-series Mac)
python scripts/02_compute_ground_truth.py

# 3. Run LLM judge on all essays (~3 min, makes ~83 API calls)
python scripts/03_run_judge.py --resume

# 4. Compare and generate validation report
python scripts/04_compare.py
```

### Script options

- `--data-dir`: Path to ArgRewrite dataset (default: `data/ArgRewrite-main/dataset`)
- `--output`: Output file path (each script has its own default)
- `--resume`: (script 03) Resume from partial output if interrupted
- `--model`: (script 03) Model for the judge (default: `claude-opus-4-6`)
- `--n-calibration`: (script 03) Number of few-shot calibration examples (default: 3)

## Outputs

| File | Description |
|------|-------------|
| `outputs/ground_truth.csv` | Fidelity vectors for all 86 (D1, D2) pairs |
| `outputs/judge_predictions.csv` | Judge-predicted vectors for 83 pairs (3 held out for calibration) |
| `outputs/validation_report.txt` | MAE, Pearson correlations, per-condition breakdown, findings |

## Fidelity vector components

1. **embedding_distance** -- Cosine distance between sentence-transformer embeddings (all-MiniLM-L6-v2)
2. **jsd** -- Jensen-Shannon divergence between unigram frequency distributions
3. **pos_delta_sum** -- Sum of absolute POS tag frequency changes (9 tags via spaCy)
4. **emotion_delta_sum** -- Sum of absolute NRC emotion category density changes (10 categories)

## Dataset

ArgRewrite-v2: 86 argumentative essays about self-driving cars, each revised after expert feedback. Students used one of four revision interfaces (conditions A/B/C/D). We use only the D1 -> D2 pairs.

Citation: Kashefi et al. (2022). "ArgRewrite V.2: an annotated argumentative revisions corpus." Language Resources & Evaluation.
