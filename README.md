# Multilingual Political Fact Verification

Neuro-Symbolic RAG framework for multilingual Indian political misinformation verification using ToRAG, CoVe, hybrid retrieval, mDeBERTa NLI, and Qwen2.5-VL.

This is the code and data companion to the M.Tech thesis *"Automated Fact Verification of Multilingual Indian Political Misinformation"* (IIIT Allahabad, Department of Information Technology, HCI specialization; supervisor: Dr. Amit Kumar).

> **Project status:** Research prototype, not a production fact-checking service. The reported evaluation is small and does not establish reliable performance across Indian languages or on original viral claims.

**Quick links:** [Notebook](./Torag%20Neuro%20Symbolic.ipynb) · [V4 results JSON](./results_ragar_v4.json) · [Dataset](#dataset) · [Architecture](#architecture) · [Search backends](#search-backends-ddgs-and-searxng) · [Run the notebook](#run-the-notebook)

## Table of contents

1. [Motivation](#motivation)
2. [What the project does](#what-the-project-does)
3. [Architecture](#architecture)
4. [Search backends: ddgs and SearXNG](#search-backends-ddgs-and-searxng)
5. [Local LLM: LM Studio + Qwen2.5-VL](#local-llm-lm-studio--qwen25-vl)
6. [Repository contents](#repository-contents)
7. [Dataset](#dataset)
8. [Restricted dataset and media access](#restricted-dataset-and-media-access-iiita-emails-only)
9. [Run the notebook](#run-the-notebook)
10. [Reported evaluation](#reported-evaluation)
11. [Research attribution](#research-attribution)
12. [Limitations and responsible use](#limitations-and-responsible-use)
13. [Future work](#future-work)
14. [License](#license)

## Motivation

Political misinformation in India circulates across many languages, platforms, and media types (text, images, video). Verifying it needs more than classifying a fact-check headline: a system must recover the claim as it was originally circulated, find relevant evidence, and keep the relationship between claim, evidence, and verdict visible.

This project has two connected parts:

1. **A verification framework** (this repository's notebook) that adapts the Chain of RAG (CoRAG) and Tree of RAG (ToRAG) methods from RAGAR to the multilingual Indian setting, using a fully local model stack.
2. **A claim-level dataset** (see [Dataset](#dataset)) that links original viral claims to fact-check articles, published verdicts, language and translation fields, platform/media metadata, and supporting sources.

While evaluating the framework on BharatFakeNewsKosh (BFNK), a data limitation became clear: its `Statement` field is a news headline, not the original viral social-media post. The dataset above was assembled to close that gap, and it enables future evaluation on original claim wording.

## What the project does

Given a claim and optional image context, the prototype gathers evidence, reasons over multiple retrieval steps, checks evidence/claim relations, and predicts one of:

- `SUPPORTED`
- `REFUTED`
- `NOT ENOUGH INFORMATION` (NEI)

The implementation combines:

- **Multimodal claim interpretation:** Qwen2.5-VL-7B through local LM Studio inference.
- **Hybrid evidence retrieval:** BM25 lexical retrieval and BGE-M3 multilingual embeddings, with web evidence discovery through two search backends: `ddgs` (DuckDuckGo) and a self-hosted SearXNG instance running in Docker.
- **Multi-hop reasoning:** Chain of RAG (CoRAG) and Tree of RAG (ToRAG)-style question generation, answer retrieval, and QA elimination.
- **Verification:** Chain of Verification (CoVe), symbolic consistency checks, and mDeBERTa-v3 NLI signals.
- **Decision support:** evidence-quality checks and score fusion before producing a verdict.

The pipeline is intended to make evidence and intermediate reasoning inspectable. Retrieved pages, translations, model outputs, and detector scores are evidence signals, not ground truth by themselves.

## Architecture

### Pipeline at a glance

```
Claim and optional image
        ↓
Qwen2.5-VL claim/context interpretation
        ↓
BM25 + BGE-M3 evidence retrieval  (web search via ddgs / SearXNG)
        ↓
CoRAG / ToRAG multi-hop question–answer reasoning
        ↓
QA elimination + symbolic checks + mDeBERTa-v3 NLI
        ↓
CoTVP prediction + CoVe verification
        ↓
SUPPORTED / REFUTED / NOT ENOUGH INFORMATION
```

### Stage by stage

| Stage | What happens |
| ----- | ------------ |
| **1. Input and provenance** | Claim text, claim language, available English translation, associated image/media, and source metadata. |
| **2. Claim interpretation** | Qwen2.5-VL-7B produces image context when an image is present. The claim is decomposed into entities, events, dates, and locations, which act as retrieval anchors and later consistency-check slots. Image context is auxiliary and cannot establish truth on its own. |
| **3. Hybrid retrieval** | Generated verification questions are sent to the search backend. Candidate evidence is ranked by a weighted blend of BM25 (lexical) and BGE-M3 (dense, multilingual) scores. |
| **4. Multi-hop reasoning** | **CoRAG** asks one question at a time, answering each with web QA or image QA, and uses earlier question–answer pairs to shape the next question. **ToRAG** generates several candidate questions in parallel, retrieves answers for each branch, and uses *QA elimination* to keep the most useful pair as context for follow-ups. |
| **5. Neuro-symbolic validation** | Symbolic checks (entity/date consistency, contradiction cues) run next to mDeBERTa-v3 NLI (entailment / contradiction / neutral). Keeping the two signals separate makes mismatches inspectable. |
| **6. Evidence-quality gate** | If the retrieved evidence is too weak (irrelevant, vague, temporally implausible, or only sharing entities with the claim), the pipeline can abstain with NEI instead of forcing a binary label. |
| **7. CoTVP + CoVe** | Chain-of-Thought Veracity Prediction (CoTVP) writes an evidence-grounded reasoning trace and an initial verdict. CoVe then generates verification questions against that explanation, retrieves answers, and revises the verdict if it finds an inconsistency. |
| **8. Output and traceability** | The final verdict is returned along with sample identifiers, evidence, scores, and reason summaries, so errors can be traced to translation, decomposition, retrieval, elimination, validation, or the final decision. |

### Reported configuration values

These come from the thesis report. Treat them as documented settings, not guarantees about every run.

| Item | Reported value |
| ---- | -------------- |
| Retrieval score | `0.40 × BM25 + 0.60 × BGE-M3` (after score normalization) |
| Search settings | Up to 10 results, 15-second timeout, 2-year temporal tolerance |
| Neuro-symbolic score | `S_NS = α·S_neural + (1−α)·S_symbolic`, with `α = 0.30` |
| Final fusion | `S_final = 0.60·S_CoTVP + 0.25·S_NS-symbolic + 0.15·S_NS-neural` |
| ToRAG branches | 2 in the V5 configuration (RAGAR's paper uses 3) |
| NLI checkpoint | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` |
| Dense embedding | `BAAI/bge-m3` |
| Random seed (sampling) | 42 |

Exact normalization, class thresholds, and the evidence-quality threshold are defined in the notebook; check it for the authoritative values.

### Models and tools

| Component | Choice | Role |
| --------- | ------ | ---- |
| Multimodal LLM | Qwen2.5-VL-7B (via LM Studio) | Image context, question generation, QA, CoTVP, CoVe |
| Lexical retrieval | BM25 | Exact term-overlap ranking |
| Dense retrieval | BGE-M3 | Multilingual semantic similarity |
| NLI | mDeBERTa-v3 | Entailment/contradiction/neutral signal |
| Web search | `ddgs` and SearXNG (Docker) | Evidence discovery |

## Search backends: ddgs and SearXNG

Evidence discovery uses two interchangeable web-search backends, so the pipeline is not tied to a single provider.

| Backend | What it is | When to use it |
| ------- | ---------- | -------------- |
| **`ddgs`** | The Python DuckDuckGo search library. No server needed, just `pip install ddgs`. | Quickest way to get started. |
| **SearXNG (Docker)** | A self-hosted metasearch engine that queries many engines and returns results as JSON. Runs locally in a container. | Better control and privacy, fewer rate-limit problems, and a stable local endpoint to point the notebook at. |

Both backends feed the same retrieval step: results are fetched, then ranked with BM25 + BGE-M3. Live web results can change or disappear between runs, so record which backend you used with each run.

### Setting up SearXNG in Docker

```bash
# Start a local SearXNG instance on http://localhost:8080
docker run -d --name searxng -p 8080:8080 searxng/searxng
```

The notebook needs SearXNG to return JSON, which is off by default. Enable it in the container's `settings.yml`:

```yaml
search:
  formats:
    - html
    - json
```

Restart the container after changing the file, then test it:

```bash
curl "http://localhost:8080/search?q=test&format=json"
```

If this returns JSON results, point the notebook's SearXNG URL setting at `http://localhost:8080`.

### Using ddgs

```bash
pip install ddgs
```

No further setup is needed. Select the `ddgs` backend in the notebook's search configuration.

> The exact variable names for choosing the backend and SearXNG URL are in the notebook's configuration cells.

## Local LLM: LM Studio + Qwen2.5-VL

All language and vision inference runs locally, with no hosted LLM API.

1. Install [LM Studio](https://lmstudio.ai/).
2. Download **Qwen2.5-VL-7B** (reported model id: `qwen/qwen2.5-vl-7b`).
3. Load the model and start LM Studio's local server (OpenAI-compatible, by default at `http://localhost:1234/v1`).
4. Make sure the base URL and model name in the notebook match your LM Studio settings.

The reported development environment was an Apple M4 Mac. The quantization level, exact software versions, and full prompt files were not recorded, so results may differ on other hardware or model builds.

## Repository contents

| File | Description |
| ---- | ----------- |
| [`Torag Neuro Symbolic.ipynb`](./Torag%20Neuro%20Symbolic.ipynb) | Main implementation and experiment notebook. |
| [`results_ragar_v4.json`](./results_ragar_v4.json) | Saved output/metrics from the V4 run. |
| `README.md` | This file. |
| `.gitignore` | Git ignore rules. |

The dataset workbook and the video collection are **not** stored in GitHub. Both are hosted on Google Drive with access restricted to IIITA accounts (see [Restricted dataset and media access](#restricted-dataset-and-media-access-iiita-emails-only)).

## Dataset

**Dataset workbook (IIITA email access only):** [https://docs.google.com/spreadsheets/d/1QJYLsyiRuqj03-_dPWVnsdy4xtE7u9vwR0yAibBZkS8/edit?usp=sharing](https://docs.google.com/spreadsheets/d/1QJYLsyiRuqj03-_dPWVnsdy4xtE7u9vwR0yAibBZkS8/edit?usp=sharing)

The workbook contains two sheets.

### Sheet `Dataset` — 315 rows × 23 columns

Each row is one fact-checked item from a fact-checking organization, with the original-language text, English translation, metadata, and (where recovered) the original viral claim.

| Column | Description |
| ------ | ----------- |
| `id` | Unique row identifier (links to the `Proofs` sheet). |
| `Author_Name` | Author of the fact-check article. |
| `Fact_Check_Source` | Fact-checking organization that published the item. |
| `Source_Type` | `IFCN` (IFCN signatory) or `Non_IFCN`. |
| `Statement` | Fact-check statement/headline in the original language. |
| `Eng_Trans_Statement` | English translation of `Statement`. |
| `News Body` | Fact-check article body in the original language. |
| `Eng_Trans_News_Body` | English translation of the article body. |
| `Media_Link` | Link to the associated media (post/video/image). |
| `Publish_Date` | Publication date of the fact-check. |
| `Fact_Check_Link` | URL of the fact-check article. |
| `News_Category` | Topic category (almost entirely `Politics`). |
| `Language` | Language of the claim/article. |
| `Region` | Region associated with the item. |
| `Platform` | Platform where the claim circulated. |
| `Text` | Whether the claim has a text component (`Yes`/`No`). |
| `Video` | Whether the claim has a video component (`Yes`/`No`). |
| `Image` | Whether the claim has an image component (`Yes`/`No`). |
| `Label` | Fact-check verdict as published (e.g. `False`, `Misleading`, `Fake`). |
| `Claim Link` | Link to the original claim/post. |
| `Original viral claim (as stated)` | The viral claim in its original wording and language. |
| `Claim Language` | Language of the original viral claim. |
| `Original viral claim (English)` | English rendering of the original viral claim. |

### Sheet `Proofs` — 19 rows × 4 columns

Supporting evidence links for selected items: `id`, `Source Links`, `Source`, `Heading`.

### Dataset snapshot

| Attribute | Breakdown |
| --------- | --------- |
| Source type | IFCN: 292 · Non-IFCN: 23 |
| Language | English 98 · Telugu 62 · Gujarati 56 · Hindi 36 · Tamil 26 · Bengali 15 · Malayalam 9 · Odia 6 · Marathi 5 · Assamese 1 · Assamese/Hindi 1 |
| Platform | Facebook 177 · X 107 · Instagram 28 · YouTube 2 · Threads 1 |
| Modality | Text 314 · Video 315 (299 `Yes`, 1 `yes`, 15 `No`) · Image 13 |
| Label (as published) | False 196 · Misleading 87 · Fake 17 · Missing Context 7 · Altered 4 · Partly False 2 · Difficult to classify 1 · Partially True 1 |

Notes on use:

- `Label` keeps the fact-checkers' original verdicts. Mapping them to `SUPPORTED` / `REFUTED` / NEI is a modelling decision and is not independently verified claim-level ground truth.
- The dataset is heavily skewed towards false/misleading items; very few items are true or partly true.
- Some values have inconsistent casing (e.g. `yes` vs `Yes` in `Video`) and `Assamese; Hindi` appears as a combined language value. Normalize before analysis.
- Translations are machine-assisted signals and may lose nuance, sarcasm, or political context. Prefer the original-language fields when available.

## Restricted dataset and media access (IIITA emails only)

| Resource | Link | Access |
| -------- | ---- | ------ |
| Dataset (Google Sheet, 23 columns) | [Open sheet](https://docs.google.com/spreadsheets/d/1QJYLsyiRuqj03-_dPWVnsdy4xtE7u9vwR0yAibBZkS8/edit?usp=sharing) | IIITA email accounts only |
| Media / video collection (Google Drive folder) | [Open folder](https://drive.google.com/drive/folders/1WbFnWrWxImpHe5FmR-XrORXtm8q0oMbE?usp=sharing) | IIITA email accounts only |

Both resources are **only accessible with an authorized IIITA email account**.

- A visible link does not grant access by itself. Sign in with your institutional (IIITA) account, or request access from the repository owner.
- Do not upload the dataset or videos to this public repository or redistribute them.
- Keep restricted media and any access credentials out of Git history.

## Run the notebook

The notebook uses a local model runtime, so a generic hosted notebook will not work without reconfiguring the model connection.

1. Install Jupyter Notebook or JupyterLab, then open [`Torag Neuro Symbolic.ipynb`](./Torag%20Neuro%20Symbolic.ipynb).
2. Install the Python packages listed in the notebook's setup/import cells. This repository does not yet include a pinned `requirements.txt`.
3. Install and start LM Studio, load **Qwen2.5-VL-7B**, and use the local inference settings expected by the notebook (see [Local LLM](#local-llm-lm-studio--qwen25-vl)).
4. Choose a search backend: `ddgs` (no setup) or SearXNG in Docker (see [Search backends](#search-backends-ddgs-and-searxng)).
5. Ensure network access is available for evidence retrieval and that the required embedding (BGE-M3) and NLI (mDeBERTa-v3) models can be downloaded and loaded.
6. If you have IIITA access, download the dataset from the restricted Google Sheet (as `Dataset.xlsx`) and place it where the notebook expects it, or update the path in the notebook.
7. Run the notebook cells in order. Review the saved V4 output in `results_ragar_v4.json`.

Exact model versions, prompts, local-server settings, package versions, and retrieval results can affect reproduction. Record these with any new run; the JSON file alone does not capture the full environment. Until those details are documented and a clean setup is tested, treat these as high-level run instructions rather than a tested installation guide.

## Reported evaluation

All reported runs use the same balanced sample of **30 BFNK-derived examples: 15 `SUPPORTED` and 15 `REFUTED`**, drawn with seed 42 from 10,494 Politics rows. The saved `results_ragar_v4.json` is the **V4** run. The thesis additionally reports a later **V5** configuration.

### Version history

| Version | Configuration summary | Weighted F1 | Accuracy |
| ------- | --------------------- | ----------: | -------: |
| V1 | ToRAG + CoTVP + CoVe | 0.5152 | not recorded |
| V2 | Baseline | 0.4505 | not recorded |
| V3 | Optimized fallbacks / hybrid retrieval | 0.5077 | 43.30% |
| **V4** | Enhanced reasoning with mDeBERTa (**saved in `results_ragar_v4.json`**) | **0.5800** | **53.33%** |
| **V5** | Full pipeline: hybrid retrieval, mDeBERTa, two ToRAG branches (latest reported) | **0.6329** | **63.30%** |

### V4 detail (matches `results_ragar_v4.json`)

| Class | Precision | Recall | F1 | Support |
| ----- | --------: | -----: | -: | ------: |
| Supported | 0.70 | 0.47 | 0.56 | 15 |
| Refuted | 0.60 | 0.60 | 0.60 | 15 |
| Not Enough Information | 0.00 | 0.00 | 0.00 | 0 |
| **Accuracy** | | | 0.5333 | 30 |
| **Weighted average** | 0.65 | 0.53 | 0.58 | 30 |

V4 confusion matrix (rows = gold, columns = predicted):

| Gold \ Predicted | Supported | Refuted | NEI |
| ---------------- | --------: | ------: | --: |
| Supported | 7 | 6 | 2 |
| Refuted | 3 | 9 | 3 |

### V5 confusion matrix (latest reported)

| Gold \ Predicted | Supported | Refuted | NEI |
| ---------------- | --------: | ------: | --: |
| Supported | 9 | 6 | 0 |
| Refuted | 5 | 10 | 0 |

### How to read these numbers

These are descriptive results from a small experiment.

- **Small sample.** Thirty items make the metrics sensitive to a handful of predictions. No statistical significance test was reported, and the results do not establish generalization.
- **Not a controlled ablation.** Several factors changed between versions, so no improvement can be credited to a single component (hybrid retrieval, mDeBERTa, branch count, CoVe, or fallbacks).
- **No NEI gold class.** The gold sample contains no NEI examples, so NEI performance cannot be measured. An NEI prediction is counted as incorrect.
- **Headline input.** The BFNK-derived evaluation used fact-check statement/headline text as a proxy because the original viral wording was not preserved as a dedicated claim field.
- **Assumed labels.** The Boolean-to-`SUPPORTED`/`REFUTED` mapping is an assumption, not independently verified claim-level ground truth.

The original-viral-claim columns in the dataset are available for future evaluation on original claim wording; they were **not** used in any of the numbers above.

## Research attribution

CoRAG and ToRAG originate in the RAGAR work by Khaliq et al.; they are used/adapted here and are **not claimed as this project's original algorithms**:

> Khaliq, M. A., Chang, P. Y.-C., Ma, M., Pflugfelder, B., & Miletić, F. (2024). "RAGAR, Your Falsehood Radar: RAG-Augmented Reasoning for Political Fact-Checking using Multimodal Large Language Models." *Proceedings of the Seventh Fact Extraction and VERification Workshop*, 280–296. https://doi.org/10.18653/v1/2024.fever-1.29

Chain of Verification (CoVe) is likewise an established method and not an invention of this project.

The implementation combines these methods with the local Qwen2.5-VL, BM25/BGE-M3 retrieval, mDeBERTa-v3 NLI, symbolic checks, and CoVe components described above.

## Limitations and responsible use

- Treat model verdicts as research outputs requiring human review, not authoritative fact-checks.
- Political verification is high-impact: a wrong `SUPPORTED`/`REFUTED` prediction can harm individuals, groups, or public debate.
- Preserve original-language claims; English renderings may lose nuance, sarcasm, or political context.
- Do not treat fact-check headlines as verbatim copies of the original social-media claims.
- A detector score, retrieval score, or model explanation is not conclusive proof.
- Live web search results vary between runs and over time.
- Image context is supported; frame-level video analysis is not implemented.
- Do not infer per-language performance from the reported 30-example sample.
- Respect platform terms, privacy, copyright, and the restricted access conditions for linked media.
- Before pushing updates, check notebook outputs and files for credentials, personal information, or material not cleared for public release.

## Future work

- Evaluate the pipeline on the new dataset's original viral claims, after verifying the workbook, links, and published verdicts.
- Compare headline-level and claim-level inputs on the same records under a controlled protocol with fixed evidence snapshots.
- Expand beyond 30 items, with confidence intervals, repeated runs, and per-language and per-verdict results.
- Add native Indian-language retrieval and cross-lingual retrieval of fact-check articles for unseen viral claims.
- Add frame-level video analysis with Qwen2.5-VL for video-bearing records.
- Run bilingual human review of original claims, translations, evidence relevance, and generated explanations.
- Audit duplicate claim URLs, article-to-post matching, missing links, and translation provenance.

## Author

**Sai Sohan B R**, M.Tech, Department of Information Technology (HCI), IIIT Allahabad. Supervisor: Dr. Amit Kumar.

## License

No license file is currently included. Until a license is added, reuse and redistribution terms for this repository are not specified.
