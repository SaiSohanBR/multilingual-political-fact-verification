# multilingual-political-fact-verification
Neuro-Symbolic RAG framework for multilingual Indian political misinformation verification using ToRAG, CoVe, hybrid retrieval, mDeBERTa NLI, and Qwen2.5-VL.
# Multilingual Political Fact Verification

Research prototype for evidence-grounded verification of multilingual Indian political misinformation. The repository currently contains a Jupyter notebook implementing the ToRAG/neuro-symbolic pipeline and a JSON export of the V4 run.

> **Project status:** Research prototype, not a production fact-checking service. The reported evaluation is small and does not establish reliable performance across Indian languages or on original viral claims.

## What the project does

Given a claim and optional image context, the prototype gathers evidence, reasons over multiple retrieval steps, checks evidence/claim relations, and predicts one of:

- `SUPPORTED`
- `REFUTED`
- `NOT ENOUGH INFORMATION` (NEI)

The implementation combines:

- **Multimodal claim interpretation:** Qwen2.5-VL-7B through local LM Studio inference.
- **Hybrid evidence retrieval:** BM25 lexical retrieval and BGE-M3 multilingual embeddings, with web evidence discovery through DuckDuckGo.
- **Multi-hop reasoning:** Chain of RAG (CoRAG) and Tree of RAG (ToRAG)-style question generation, answer retrieval, and QA elimination.
- **Verification:** Chain of Verification (CoVe), symbolic consistency checks, and mDeBERTa-v3 NLI signals.
- **Decision support:** evidence-quality checks and score fusion before producing a verdict.

The pipeline is intended to make evidence and intermediate reasoning inspectable. Retrieved pages, translations, model outputs, and detector scores are evidence signals—not ground truth by themselves.

## Pipeline at a glance

```text
Claim and optional image
        ↓
Qwen2.5-VL claim/context interpretation
        ↓
BM25 + BGE-M3 evidence retrieval
        ↓
CoRAG / ToRAG multi-hop question–answer reasoning
        ↓
QA elimination + symbolic checks + mDeBERTa-v3 NLI
        ↓
CoTVP prediction + CoVe verification
        ↓
SUPPORTED / REFUTED / NOT ENOUGH INFORMATION
```

## Repository contents

| File | Status | Description |
|---|---|---|
| `Torag Neuro Symbolic.ipynb` | Available | Main implementation and experiment notebook. |
| `results_ragar_v4.json` | Available | Saved output/metrics from the V4 run. |
| `Dataset.xlsx` | Planned | Dataset workbook; add only after checking that its contents may be shared publicly. |

The separate video collection is not stored in GitHub. Its Drive folder should remain restricted to authorized IIITA accounts.

## Run the notebook

The notebook uses a local model runtime, so a generic hosted notebook will not work without reconfiguring the model connection.

1. Install Jupyter Notebook or JupyterLab, then open `Torag Neuro Symbolic.ipynb`.
2. Install the Python packages listed in the notebook's setup/import cells. This repository does not yet include a pinned `requirements.txt`.
3. Install and start LM Studio, load **Qwen2.5-VL-7B**, and use the local inference settings expected by the notebook.
4. Ensure network access is available for DuckDuckGo evidence retrieval and that required embedding/NLI models can be loaded.
5. Run the notebook cells in order. Review the saved V4 output in `results_ragar_v4.json`.

Exact model versions, prompts, local-server settings, package versions, and retrieval results can affect reproduction. Record these with any new run; the JSON file alone does not capture the full environment. Until those details are documented and a clean setup is tested, treat these as high-level run instructions rather than a tested installation guide.

## Reported V4 evaluation

The V4 report describes a balanced sample of 30 BFNK-derived examples: 15 `SUPPORTED` and 15 `REFUTED`.

| Metric | Reported value |
|---|---:|
| Accuracy | 53.33% |
| Weighted F1 | 0.5800 |
| Sample size | 30 |

These are descriptive results from a small experiment. No statistical significance test was reported, and the results do not establish generalization. The gold sample contains no NEI examples, so NEI performance cannot be measured. The earlier BFNK-derived evaluation used fact-check statement/headline text as a proxy because the original viral wording was not preserved as a dedicated claim field. Its assumed Boolean-to-`SUPPORTED`/`REFUTED` mapping is not independently verified claim-level ground truth.

## Dataset and restricted video access

The Excel dataset is planned for a later upload. Before publishing it, verify the workbook contents, document the schema and source/translation fields, and confirm that public release is permitted. Do not commit private or access-restricted video files to this repository.

<!-- Replace the placeholder below with the restricted Google Drive folder URL before publishing. -->
**Video collection (IIITA email access only):** `PASTE_RESTRICTED_DRIVE_FOLDER_LINK_HERE`

The Drive folder is intended only for authorized IIITA accounts. A visible link in this README does not grant access by itself; use an institutional account and request access if needed. Do not upload restricted videos directly to this public repository.

Before pushing updates, check notebook outputs and files for credentials, personal information, or material that is not cleared for public release. Keep restricted media and any access credentials out of Git history.

## Research attribution

CoRAG and ToRAG originate in the RAGAR work by Khaliq et al.; they are used/adapted here and are **not claimed as this project's original algorithms**:

> Khaliq, M. A., Chang, P. Y.-C., Ma, M., Pflugfelder, B., & Miletić, F. (2024). “RAGAR, Your Falsehood Radar: RAG-Augmented Reasoning for Political Fact-Checking using Multimodal Large Language Models.” *Proceedings of the Seventh Fact Extraction and VERification Workshop*, 280–296. [https://doi.org/10.18653/v1/2024.fever-1.29](https://doi.org/10.18653/v1/2024.fever-1.29)

The implementation combines these methods with the local Qwen2.5-VL, BM25/BGE-M3 retrieval, mDeBERTa-v3 NLI, symbolic checks, and CoVe components described above.

## Limitations and responsible use

- Treat model verdicts as research outputs requiring human review, not authoritative fact-checks.
- Preserve original-language claims; English renderings may lose nuance, sarcasm, or political context.
- Do not treat fact-check headlines as verbatim copies of the original social-media claims.
- A detector score, retrieval score, or model explanation is not conclusive proof.
- Respect platform terms, privacy, copyright, and the restricted access conditions for linked media.
- Do not infer per-language performance from the reported 30-example sample.

## License

No license file is currently included. Until a license is added, reuse and redistribution terms for this repository are not specified.
