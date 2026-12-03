# AutoFactNLI (independent reimplementation)

Reimplementation of the **AutoFactNLI** hallucination-detection pipeline from *HaluCheck: Explainable and verifiable
automation for detecting hallucinations in LLM responses* (Heo, Son & Park, Expert Systems with Applications, 2025).
This is **not** the authors' code and has **not** been shown to reproduce their numbers. Read
[`docs/research_notes.md`](docs/research_notes.md) first: several details (exact prompt, retrieval settings, TRUE
checkpoint, threshold protocol) could not be verified, and each choice is labelled there.

Pipeline: sentence -> atomic facts (LLM, 8-shot) -> top-K Wikipedia passages (GTR + FAISS) -> TRUE NLI entailment
score per fact -> mean per sentence -> flagged hallucinated if `score <= threshold`.

## Status

* Implemented and unit-tested offline: config, corpus chunking, index build/save/load, decomposition prompt + parser,
  aggregation, pipeline with failure handling, HaluEval loading, leak-free splits, metrics, threshold selection.
* A separate six-document GTR/FAISS smoke fixture has run successfully on CPU: GTR-Base produced 768-dimensional
  vectors, the FAISS index persisted/reloaded, and all four known documents ranked first.
* AttrScore, TRUE, and LLM decomposition have not run; the full real-model path remains untested end to end. The
  default is the verified 3B `osunlp/attrscore-flan-t5-xl` attribution checkpoint, not TRUE.
* The offline demo and `--mock` evaluation use toy components and say nothing about accuracy.

## Setup (you run this; the code never installs anything)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell/VS Code); Linux/Colab: source .venv/bin/activate
pip install -r requirements.txt
```

Colab: `!git clone`/upload the repo, `%cd autofactnli`, `!pip install -r requirements.txt`, then use the same
commands below with a `!` prefix. All scripts run from the repository root.

## First commands

```bash
python -m pytest tests -q                 # offline, no downloads
python scripts/run_demo.py                # offline synthetic demo
python scripts/evaluate.py --mock --dataset <any HaluEval-format file> --n-tune 20 --n-test 20   # harness smoke test
```

## Real run (downloads models on first use; large)

1. **Corpus**: extract Wikipedia yourself (e.g. WikiExtractor) to a `.jsonl` (`{"id","title","text"}`) or a directory of
   `.txt` files. The project never downloads a dump.
   `python scripts/prepare_data.py corpus --input <path> --output data/passages.jsonl`
2. **Index**: `python scripts/build_index.py` (downloads GTR-Base ~0.4 GB; use a subset first, FAISS flat index is exact
   and memory-hungry on full Wikipedia).
3. **Dataset**: download HaluEval `qa_data.json` manually from the official repository into `data/halueval/`.
4. **Splits** (optional, for reuse): `python scripts/prepare_data.py splits --n-tune 200 --n-test 500`
5. **Try one input**: `python scripts/run_demo.py --mode real --text "..."`
6. **Evaluate** (expensive): `python scripts/evaluate.py --n-tune 200 --n-test 500`

Hardware: the default `osunlp/attrscore-flan-t5-xl` is a 3B FLAN-T5-XL attribution model, so it is substantially
more practical on a 15 GB T4 than TRUE XXL. It uses AttrScore's documented claim/reference prompt and generated
three-way labels: `Attributable` maps to support 1.0; `Contradictory` and `Extrapolatory` map to 0.0. This is **not
TRUE** and is not an exact paper reproduction. The verified TRUE option remains configurable as
`--set nli.backend=true_t5 --set nli.checkpoint=google/t5_xxl_true_nli_mixture`; it is 11B and may need 4-bit
quantisation. `hf_classifier` is a separate non-TRUE option.
Decomposition defaults to a small local model; for an API/local server use
`--set decomposition.backend=openai_compatible --set decomposition.model=<name>` (+ `decomposition.api_base`, env var
`OPENAI_API_KEY`).

## Incremental GTR + FAISS validation

Before preparing Wikipedia, run the checked-in local smoke fixture. This loads only the configured
`sentence-transformers/gtr-t5-base` embedder and FAISS; it does **not** load the decomposition model or TRUE T5-XXL.

```bash
python scripts/validate_retrieval.py
```

It prepares `data/smoke_retrieval/documents.jsonl` into
`artifacts/smoke_retrieval/passages.jsonl`, builds and reloads a FAISS index at
`artifacts/smoke_retrieval/index`, then prints three hits for each query. A successful run starts with
`OK: 6 passages; dim=768; backend=faiss`. `[OK]` means the known document ranked first; `[CHECK]` means the mechanics
worked but that ranking needs inspection. Neither result is an accuracy claim or paper reproduction.

The equivalent individual CLI stages are:

```powershell
python scripts/prepare_data.py corpus --input data/smoke_retrieval/documents.jsonl --output artifacts/smoke_retrieval/passages.jsonl
python scripts/build_index.py --passages artifacts/smoke_retrieval/passages.jsonl --index-dir artifacts/smoke_retrieval/index
```

Only after retrieval validates, this command exercises the full configured pipeline against that index. It will download
and load the configured decomposition model and TRUE T5-XXL, so it is not a lightweight check:

```powershell
python scripts/run_demo.py --mode real --set retrieval.index_dir=artifacts/smoke_retrieval/index --text "The Eiffel Tower is in Paris."
```

The model-dependent pytest contract is opt-in and can be run instead of the validator when you specifically want it:

```powershell
$env:AUTOFACTNLI_RUN_REAL_GTR = "1"
python -m pytest tests/test_retrieval_smoke.py -m real_model -q
Remove-Item Env:AUTOFACTNLI_RUN_REAL_GTR
```

## Small Colab AttrScore smoke test (downloads only the configured support model)

This does not build a corpus/index or run evaluation. It verifies that the real default model loads and scores one
evidence/claim pair using AttrScore's documented prompt.

```bash
!pip install -r requirements.txt
!python scripts/smoke_true_nli.py --set device=cuda
```

The expected output names `osunlp/attrscore-flan-t5-xl` and prints a finite `entailment_score`. A load/OOM/error is
intentionally an error (unscored); no mock score is substituted. This confirms model loading only, not paper
reproduction.

## Evaluation protocol (leak-free)

Each HaluEval QA sample gives two examples (right answer = factual, hallucinated answer = hallucinated). Samples are
split by unique question into disjoint **tune** and **test** sets. The threshold is chosen on tune only (maximising F1
or accuracy over observed scores; ties -> smallest threshold) and applied unchanged to test. `results.json` records the
threshold selection, accuracy/precision/recall/F1, confusion matrix, unscored counts, split sizes and seed.

## HaluEval knowledge-evidence diagnostic

To evaluate decomposition and fact-level NLI without the retrieval component, run the diagnostic below. It
decomposes each full question-answer with the configured decomposer, scores each fact against that HaluEval row's
supplied `knowledge`. It also scores the original full question-answer claim to guard against the decomposer omitting
an answer-critical assertion. The final answer score is the mean of the valid decomposed-fact mean and this claim
score. Empty decompositions fall back to the full question-answer for the fact score.

This uses dataset-provided evidence: it is not an end-to-end retrieval result and does not test detection without
evidence. The Wiki dump and index are not used. Threshold tuning uses only the tune split; use a separate output
directory.

```bash
python scripts/evaluate_halueval_knowledge.py --n-tune 500 --n-test 500 --output-dir artifacts/eval_halueval_knowledge_bart \
  --set device=cuda \
  --set decomposition.backend=hf \
  --set decomposition.model=Qwen/Qwen2.5-1.5B-Instruct \
  --set nli.backend=hf_classifier \
  --set nli.checkpoint=facebook/bart-large-mnli \
  --set nli.entailment_label=entailment
```

Add `--splits <path-to-splits.json>` to compare directly against another run's exact question split. The report includes
threshold-based test metrics and hallucination AUC, which measures score separation independently of a chosen threshold.
HaluEval's `knowledge` can serve directly as evidence for these examples, so no Wiki dump is required for this
diagnostic. To run retrieval as part of the full pipeline, an external corpus and index are still needed; using the
same row's supplied knowledge is evidence injection, not retrieval.

## Supervised HaluEval score calibration

After producing the full `claimcheck` knowledge run above, an optional experiment trains a logistic-regression
classifier on the saved claim/fact score features. It uses HaluEval labels from tune questions, reserves a subset of
those questions to choose the probability threshold, and evaluates once on the saved test questions. This is
HaluEval-supervised and diagnostic only; it is not zero-shot, does not test retrieval, and may not generalize to other
datasets. It is an experiment, not a guarantee of higher test metrics. `--model-type random_forest` selects the
depth-5, 100-tree configuration that was most frequently chosen in the nested tune-only screening; the default
remains logistic regression.

```bash
pip install -r requirements.txt
python scripts/train_halueval_score_classifier.py \
  --input-dir artifacts/my_knowledge_run \
  --output-dir artifacts/my_classifier_output \
  --dataset data/halueval/qa_data.json
```

In Colab, prefix the command with `!`. Keep the input run's `splits.json` and score files together; the script checks
that the saved rows match the split and dataset, then writes the classifier, calibrated test predictions, and metrics
to the new output directory. Do not select settings based on the test metrics.

To screen logistic-regression and nonlinear tree classifier settings without using the saved test split, run nested
grouped cross-validation on the tune questions:

```bash
python scripts/cv_halueval_score_classifier.py \
  --input-dir artifacts/my_knowledge_run \
  --output-dir artifacts/my_cv_output \
  --dataset data/halueval/qa_data.json
```

The CV procedure only uses tune rows. Within each outer fold it selects a classifier only if inner-fold accuracy,
F1, and AUC all exceed the baseline; otherwise it falls back to the baseline. Its outer-fold results screen that
selection procedure, but do not guarantee gains on a fresh test set. Use a never-before-inspected test split for any
final performance claim.

## Final no-retrieval HaluEval evaluation

To use all 10,000 QA records while retaining a test set, place 8,000 question groups in tune and 2,000 in test.
The split helper reserves test questions only from question indices not present in any earlier saved evaluation
split; all other questions (including prior development examples) are assigned to tune. The factual and hallucinated
answers for each question stay together. Do not fit and report on all 10,000 as if they were test data.

```bash
python scripts/prepare_halueval_final_split.py \
  --dataset data/halueval/qa_data.json \
  --artifacts-dir artifacts \
  --output artifacts/halueval_all10k_seed2029/splits.json \
  --n-test 2000 \
  --seed 2029 \
  --use-all-data
```

The output split and manifest are already saved in this workspace. Copy
`artifacts/halueval_all10k_seed2029/` to the same location under the Jupyter repository root (the user's folder named
`comp`). Check that the notebook's current directory is that repository root, containing `scripts/`, `configs/`, and
`data/`. The GPU is presented as an H100 MIG instance with about 40 GB available; verify `torch.cuda.is_available()`
and `nvidia-smi` in the notebook before the long run. The commands below run the knowledge-backed diagnostic, not
retrieval:

```bash
python scripts/evaluate_halueval_knowledge.py \
  --dataset data/halueval/qa_data.json \
  --splits artifacts/halueval_all10k_seed2029/splits.json \
  --n-tune 8000 --n-test 2000 \
  --output-dir artifacts/eval_halueval_all10k_seed2029 \
  --set seed=2029 --set device=cuda \
  --set decomposition.batch_size=8 \
  --set decomposition.backend=hf \
  --set decomposition.model=Qwen/Qwen2.5-1.5B-Instruct \
  --set nli.batch_size=16 \
  --set nli.backend=hf_classifier \
  --set nli.checkpoint=facebook/bart-large-mnli \
  --set nli.entailment_label=entailment

python scripts/train_halueval_score_classifier.py \
  --input-dir artifacts/eval_halueval_all10k_seed2029 \
  --output-dir artifacts/eval_halueval_all10k_random_forest_seed2029 \
  --dataset data/halueval/qa_data.json \
  --model-type random_forest --seed 2029
```

Prefix shell commands with `!` in notebook cells. With 8,000 tune questions, the trainer uses 6,400 for fitting and
1,600 for calibration; the 2,000 test questions remain held out from fitting and threshold selection. It compares
the classifier and score-threshold baseline with thresholds chosen on the same calibration questions and objective.
This tests all dataset records as either development or holdout, but the holdout is not blinded and model development
has already been informed by earlier HaluEval experiments. Report it as an expanded, exploratory HaluEval
knowledge-backed no-retrieval evaluation, not as a fresh independent benchmark or a direct HaluCheck comparison.
After viewing the test metrics, do not tune on this split.

## Exploratory HaluEval retrieval comparison

The retrieval evaluation below uses the same saved seed-2028 question split as the no-retrieval diagnostic, but it
gets evidence only from the configured corpus index. It does **not** use HaluEval's `knowledge` field as evidence.
The SimpleWiki index must be present at `artifacts/simplewiki_all_index/`; do not rebuild it for this run. This split
has already been inspected, so treat every result and paired interval as exploratory, not as an untouched final test.

The actual retrieval CLI is `scripts/evaluate.py`: it runs decomposition, GTR query embedding, FAISS top-K retrieval,
NLI against retrieved passages, and threshold selection on the saved tune questions. It saves the actual split,
effective config and index metadata, per-example scores, and full retrieved passage text/rank/similarity/NLI evidence.
Run in Colab after uploading the repository, HaluEval data, saved split, no-retrieval outputs, and the existing index:

```bash
python scripts/evaluate.py \
  --dataset data/halueval/qa_data.json \
  --splits artifacts/halueval_final_seed2028/splits.json \
  --output-dir artifacts/eval_halueval_retrieval_simplewiki_seed2028 \
  --set seed=2028 \
  --set device=cuda \
  --set retrieval.index_dir=artifacts/simplewiki_all_index \
  --set retrieval.index_backend=faiss \
  --set retrieval.embedding_model=sentence-transformers/gtr-t5-base \
  --set retrieval.embedding_dim=768 \
  --set retrieval.max_seq_length=256 \
  --set retrieval.normalize=true \
  --set retrieval.top_k=5 \
  --set aggregation.evidence_mode=max \
  --set aggregation.no_evidence_policy=zero \
  --set aggregation.nan_policy=skip \
  --set decomposition.backend=hf \
  --set decomposition.model=Qwen/Qwen2.5-1.5B-Instruct \
  --set nli.backend=hf_classifier \
  --set nli.checkpoint=facebook/bart-large-mnli \
  --set nli.entailment_label=entailment \
  --set evaluation.criterion=f1
```

In a notebook, prefix the command with `!`. These settings match the earlier decomposition/NLI models where
compatible; retrieval scoring differs because evidence now comes from SimpleWiki and uses top-5 passage
max-aggregation. Keep the output directory new and unique. Do not select retrieval settings based on these test
metrics. The report's evidence source and `retrieval_settings` record the index and retrieval protocol.

After the run, compare only its matched test question IDs against the saved HaluEval-knowledge baseline and the
tune-trained classifier, then audit how much HaluEval knowledge text overlaps the whole corpus versus retrieved
passages:

```bash
python scripts/compare_halueval_retrieval.py \
  --retrieval-dir artifacts/eval_halueval_retrieval_simplewiki_seed2028 \
  --baseline-dir artifacts/eval_halueval_final_seed2028 \
  --classifier-dir artifacts/eval_halueval_final_random_forest_seed2028 \
  --dataset data/halueval/qa_data.json \
  --output artifacts/eval_halueval_retrieval_simplewiki_seed2028/paired_comparison.json

python scripts/audit_halueval_corpus.py \
  --dataset data/halueval/qa_data.json \
  --run-dir artifacts/eval_halueval_retrieval_simplewiki_seed2028 \
  --index-dir artifacts/simplewiki_all_index \
  --output artifacts/eval_halueval_retrieval_simplewiki_seed2028/evidence_coverage.json
```

The paired comparison reports accuracy, precision, recall, F1, AUC, unscored counts, point differences and
question-level bootstrap intervals for metric differences. The audit compares five-token lexical overlap with HaluEval's knowledge across the
entire saved index and in the retrieved passages. Corpus-wide overlap without retrieved overlap suggests a possible
retrieval miss; low overlap in both suggests possible corpus coverage failure. These are lexical proxies only—not
proof that relevant supporting/contradicting evidence is semantically present or absent.
The evaluation also counts no-evidence and retrieval-failure facts separately from unscored examples: the configured
`no_evidence_policy=zero` assigns score 0 to a fact without retrieved evidence, so such facts are not automatically
included in the unscored count.

### Diagnose query formulation on tune questions

To compare the current `question + fact` retrieval query against `fact-only` and `question-only` alternatives without
using the held-out test rows, run the tune-only diagnostic below. It checks the source run's split and dataset hash,
reads only `tune_results.jsonl`, and loads the configured index without modifying it. It saves all three retrieval
results plus a balanced sample of 50 tune question pairs (one fact from each answer) for manual relevance judgments.
The review sample hides answer labels and source row IDs; paired facts are shuffled within anonymous question-pair IDs.
Leave each judgment blank until reviewing the passages; use `relevant`, `partially_relevant`, or `irrelevant`.
Similarity scores and passage overlap are not relevance labels.

```bash
python scripts/diagnose_retrieval_queries.py \
  --run-dir artifacts/eval_halueval_retrieval_all10k_seed2029 \
  --dataset data/halueval/qa_data.json \
  --index-dir artifacts/simplewiki_all_index \
  --output-dir artifacts/diagnose_retrieval_queries_all10k_tune_seed2029 \
  --sample-questions 50 \
  --seed 2029 \
  --top-k 5 \
  --device cuda \
  --batch-size 64
```

Inspect `summary.json` for how the query formulations change the retrieved top-5 sets and `manual_review.jsonl` for
the blinded-to-knowledge relevance review. `query_comparison.jsonl` contains the complete per-fact results. HaluEval
labels are used only to balance the manual sample; the supplied `knowledge` field is not read as query text or
retrieval evidence. Treat any query-formulation changes as development hypotheses and do not re-evaluate or tune on
the inspected test split.

## Audit whether the corpus contains HaluEval evidence

After a full retrieval evaluation, compare the HaluEval `knowledge` text against the indexed passages and the passages
saved by the evaluator:

```bash
python scripts/audit_halueval_corpus.py \
  --dataset data/halueval/qa_data.json \
  --run-dir artifacts/eval_bart_simplewiki_full \
  --index-dir artifacts/simplewiki_all_index \
  --output artifacts/eval_bart_simplewiki_full/evidence_coverage.json
```

The script uses the run's saved test split. Its five-token phrase overlap is a lexical proxy, not proof of semantic
evidence: low overlap may also arise from different wording, Wikipedia revisions, or passage boundaries. If the
corpus-wide overlap is substantially higher than overlap in the saved retrieved passages, evidence may be present
but missed by the retrieval/query path. If both are low, the corpus may lack matching text, but inspect examples
before concluding that. A truncated Wiki dump cannot be audited as a valid corpus; it must first be fully extracted
and indexed. Comparing a newly built corpus requires running an evaluation with that index as well.

## Layout

`configs/default.yaml` (all settings; override with `--set section.key=value`) · `src/autofactnli/` (library) ·
`scripts/` (CLIs) · `tests/` (offline) · `docs/research_notes.md` · `progress.txt`.

Failure handling: empty decompositions fall back to the whole sentence (or stay unscored), retrieval/NLI/decomposer
errors and NaN scores are recorded as warnings and handled by explicit policies in `aggregation.*`; nothing is silently
dropped.
