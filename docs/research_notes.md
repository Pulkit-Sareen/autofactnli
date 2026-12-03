# Research notes (checked 2026-10-27)

Labels: **PAPER-SPECIFIED** (confirmed in an accessible source about the target paper), **VERIFIED EQUIVALENT**
(checked against official documentation of the component), **RECONSTRUCTION CHOICE** (my decision; not confirmed).

## 1. Which paper?

* Target: Heo, Son & Park, *HaluCheck: Explainable and verifiable automation for detecting hallucinations in LLM
  responses*, Expert Systems with Applications, 2025 (ScienceDirect PII S0957417425003343). It introduces **AutoFactNLI**.
* **Not** the target: arXiv 2505.17558 ("Teaching with Lies", Pandit et al.) also names a model "HaluCheck", but it is a
  DPO/curriculum paper (MiniCheck, Llama-3.2). I read it: it contains no AutoFactNLI, GTR, FAISS or TRUE.
* **Access limit:** the publisher site blocks automated access, so I could read only the abstract, highlights and
  search snippets (plus one secondary summary), **not the full text**. Everything below that depends on the
  full text is therefore unconfirmed.

## 2. What was and was not confirmed

| Item | Status | Basis |
|---|---|---|
| Pipeline: decompose response into atomic facts -> retrieve documents -> entailment-based scoring -> flag sentences | PAPER-SPECIFIED | ESWA abstract/highlights, SNU record |
| Evaluated on HaluEval; compared with SelfCheckNLI (best accuracy slightly lower, best F1 near parity, high recall) and a GPT-4 judge | PAPER-SPECIFIED | ESWA abstract/highlights (numbers not retrieved) |
| 8-shot decomposition with `text-davinci-003` | **Unconfirmed** (task brief) | Consistent with FActScore, which used text-davinci-003 for atomic-fact generation; the HaluCheck prompt itself was not retrieved |
| Exact 8-shot prompt text | **Unresolved** | Not retrievable. Code uses 8 ORIGINAL demonstrations -> RECONSTRUCTION CHOICE |
| GTR-Base, 768-d | **Unconfirmed** (task brief) | `sentence-transformers/gtr-t5-base` is 768-d per my background knowledge (not re-fetched); the code asserts the dimension at load time |
| FAISS over Wikipedia; snapshot, chunking, metric, top-K | **Unresolved** | Defaults: 100-word windows with title prefix, inner product on L2-normalised vectors (cosine), exact `IndexFlatIP`, top-K = 5 -> all RECONSTRUCTION CHOICE |
| TRUE checkpoint | **Partly verified** | Official card for `google/t5_xxl_true_nli_mixture`: binary label `'1'` entailment / `'0'` no entailment; input `premise: ... hypothesis: ...`. The card says it is trained *similarly to* the TRUE paper's model but on a different dataset mix (SNLI, MNLI, FEVER, SciTail, PAWS, VitaminC instead of ANLI) -> which checkpoint the paper used is unconfirmed |
| TRUE T5-XL availability | **Verified unavailable** | On 2026-10-27, Hugging Face did not expose `google/t5_xl_true_nli_mixture`; Hugging Face search found no published TRUE-compatible T5-XL checkpoint. TRUE XXL remains an explicit configurable option rather than an invented XL replacement. |
| Default XL support model | VERIFIED EQUIVALENT FOR ATTRIBUTION, **not TRUE** | `osunlp/attrscore-flan-t5-xl` is a 3B FLAN-T5-XL checkpoint fine-tuned on AttrScore. Its official implementation prompts claim/reference attribution and generates `Attributable`, `Contradictory`, or `Extrapolatory`; code maps only `Attributable` to 1.0. |
| TRUE input format + label tokens | VERIFIED EQUIVALENT | model card |
| Entailment score extraction | RECONSTRUCTION CHOICE | P("1") renormalised over {"0","1"} at the first decoder step; a warning fires if those tokens hold <50% of the mass |
| Per-fact score over top-K passages | RECONSTRUCTION CHOICE | max over passages (`concat` mode available) |
| Sentence score = mean of atomic-fact scores; flag iff score <= threshold | Task brief; consistent with "evaluates each sentence" | Implemented exactly (inclusive `<=`) |
| Threshold-tuning protocol | **Unresolved** | The paper's "Best Accuracy / Best F1" wording suggests a threshold maximising the metric; whether it was tuned on a separate split is unknown. I use disjoint tune/test splits (stricter) |
| HaluEval QA fields/size | Partly verified | 35k total samples, 10k per task (search snippets). Fields `question`, `right_answer`, `hallucinated_answer`, `knowledge` are from background knowledge, not re-fetched; the loader validates them and fails loudly |
| Unit of evaluation for QA | RECONSTRUCTION CHOICE | each sample -> 2 examples (right = 0, hallucinated = 1); text = `Question: ... Answer: ...` (short answers are not decomposable alone) |
| Decomposition model | RECONSTRUCTION CHOICE | `text-davinci-003` is retired; default is local `Qwen/Qwen2.5-1.5B-Instruct`, plus an OpenAI-compatible HTTP backend. **Not the original model** |

## 3. Unresolved uncertainties (could change results)

1. Exact decomposition prompt and model; small local models decompose worse than text-davinci-003.
2. Wikipedia snapshot, passage size, whether titles are prepended, top-K, similarity metric.
3. Which TRUE checkpoint, and how the paper turned it into a score.
4. How multiple retrieved passages are combined per fact.
5. Threshold protocol and HaluEval sample sizes; HaluEval answers are produced from HotpotQA-style questions, so
   Wikipedia coverage of the gold facts matters a lot for any score you get.
6. Compute: the default AttrScore FLAN-T5-XL is 3B and selected for T4 feasibility, but changes the scoring model and
   procedure from TRUE. The 11B TRUE option needs roughly 22 GB in bf16 (more in fp32); `nli.quantization=4bit` may
   be required. `nli.backend=hf_classifier` remains a clearly-labelled non-TRUE option.

## 4. Claims policy

No evaluation has been run with real models. Any number this code prints is from your run on your data; none
should be described as reproducing the paper unless you have confirmed the items above. In particular, running the
public XXL checkpoint (or a quantised version of it) is not an exact reproduction of an unverified paper checkpoint;
an unverified XL model must not be described as TRUE.

## 5. Incremental implementation validation

The repository contains a distinct six-document local fixture in `data/smoke_retrieval/` and
`scripts/validate_retrieval.py`. It prepares passages, uses the configured
`sentence-transformers/gtr-t5-base` embedder to build a FAISS index, saves/reloads it, verifies metadata, and prints
top-K results for known queries. It intentionally does not create a decomposer or TRUE scorer.

This integration check ran successfully on the local fixture on CPU: GTR-Base returned 768-dimensional vectors, the
FAISS index persisted/reloaded, and each of four known documents ranked first. It is not evidence that retrieval
quality beyond the fixture, the full AutoFactNLI pipeline, or any paper-specific retrieval choice has been validated.
The paper's Wikipedia snapshot, chunks, metric, top-K, and aggregation remain unresolved as described above.
