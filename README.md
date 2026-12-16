# Lexical vs. Semantic Approaches for Detecting Code-Understandability Comments in Software Reviews

A comparative NLP and ML study on automatically identifying understandability-related code-review comments using TF-IDF and MPNet sentence embeddings with Logistic Regression.

## Research Questions

1. Can NLP and ML automatically identify understandability-related review comments?
2. Do semantic representations outperform lexical representations for this task?

## Dataset

[CODE-UP](https://github.com/codeupcrc/codeupcrc.github.io) contains 2,401 annotated review comments from 363 software projects. After excluding 56 `Discard` records, 2,345 comments remain: 1,012 positive and 1,333 negative.

The predictive input is `bodyText`; the binary target is `label` (No = 0, Yes = 1). Record and project identifiers are retained as metadata only.

| Split | Train | Validation | Test |
|---|---:|---:|---:|
| Stratified | 1,641 | 352 | 352 |
| Project-grouped | 1,639 | 352 | 354 |

Stratified partitioning preserves class proportions; project-grouped partitioning prevents project overlap across partitions.

## Methodology

- **Lexical:** Combined word (1–2) and character (3–5) TF-IDF n-grams in the selected models.
- **Semantic:** Frozen [`all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) encoder, producing 768-dimensional embeddings with a 384-token input limit.
- **Supplementary:** Controlled and validation-optimized word-only/character-only ablation, and hybrid fusion of L2-normalized lexical and weighted semantic feature blocks.

All pipelines use Logistic Regression. Data-dependent feature extractors and classifiers are fitted on training data; hyperparameters are selected using validation macro-F1 at threshold 0.5, followed by validation-based threshold optimization. Controlled ablation instead uses a fixed threshold of 0.5 and matched classifier hyperparameters.

## Results

Test performance using validation-selected configurations (all scores on a 0–1 scale):

| Model | Stratified accuracy | Stratified macro-F1 | Grouped accuracy | Grouped macro-F1 |
|---|---:|---:|---:|---:|
| Majority baseline | — | 0.3623 | — | 0.3622 |
| Combined TF-IDF (primary) | 0.7273 | 0.7147 | **0.7910** | **0.7839** |
| MPNet (primary) | 0.7244 | 0.7214 | 0.7373 | 0.7353 |
| Word-only TF-IDF | 0.6932 | 0.6846 | 0.7627 | 0.7552 |
| Character-only TF-IDF | 0.7500 | 0.7415 | 0.7542 | 0.7506 |
| Hybrid | **0.7585** | **0.7457** | 0.7655 | 0.7606 |

### Key Findings

- Both primary pipelines substantially outperform the majority-class baselines.
- Among the primary pipelines, MPNet achieves higher positive-class recall and TF-IDF higher positive-class precision in both splits. MPNet also achieves higher recall on the original implicit-annotation subgroups.
- Hybrid fusion achieves the highest observed stratified macro-F1; combined TF-IDF performs best under project-grouped evaluation.
- Exact McNemar tests with Holm correction and paired project-level bootstrap (10,000 iterations, 95% percentile CIs) establish no statistically significant superiority between the primary classifiers. This does not establish equivalence.
- Excluding overlapping test texts without retraining reduces macro-F1 by less than 0.5 percentage points; the primary macro-F1 rankings remain unchanged.
- Qualitative review of 60 balanced error/disagreement records highlights software-specific terminology, implicit concerns and missing context.

Detailed metrics, predictions, figures and statistical analyses are available in [`results/`](results/) and [`notebooks/results_analysis.ipynb`](notebooks/results_analysis.ipynb).

## Repository Structure

```text
 data/                  Raw dataset and processed partitions
 src/                   Preprocessing, training, evaluation and analysis scripts
 notebooks/             Dataset exploration and results analysis
 results/
 ├── metrics/           Evaluation metrics and statistical comparisons
 ├── models/            Saved Logistic Regression model artifacts
 ├── predictions/       Record-level predictions
 ├── error_analysis/    Error records and reviewed annotations
 ├── figures/           Experimental visualizations
 └── supplementary/    TF-IDF ablation and hybrid experiment outputs
 requirements.txt       Full dependency snapshot
```

## Setup

Original environment: **Python 3.10.10, Windows, scikit-learn 1.7.2, PyTorch 2.10.0+cu128 (CUDA 12.8)**.

From the repository root, using Windows Command Prompt:

```cmd
python -m venv nlp_ml
nlp_ml\Scripts\activate
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

For CPU-only or alternative CUDA configurations, use the [PyTorch installation guide](https://pytorch.org/get-started/locally/) and adapt the CUDA-specific requirements as necessary. A fresh environment installation has not been independently verified.

## Reproduce the Experiments

Place the [original dataset TSV](https://github.com/codeupcrc/codeupcrc.github.io/blob/main/csv/dataset.tsv) at `data/raw/dataset.tsv`. Run the scripts from the repository root in this order:

```bash
python src/data_preprocessing.py
python src/data_splitting_stratified.py
python src/data_splitting_project_grouped.py
python src/tfidf_model.py
python src/semantic_model.py
python src/evaluation.py
python src/error_analysis.py
python src/tfidf_ablation.py
python src/hybrid_model.py
```

MPNet is downloaded automatically if not cached; CUDA is used when available.

Run `notebooks/dataset_exploration.ipynb` for exploratory analysis and `notebooks/results_analysis.ipynb` for the final statistical analysis, tables and figures. The latter requires completed primary and supplementary outputs. Register the notebook kernel if needed:

```bash
python -m ipykernel install --user --name nlp_ml --display-name "Python (nlp_ml)"
```

**Reproducibility:** Back up existing outputs before rerunning scripts. Preserve `results/error_analysis/qualitative_annotation_reviewed.csv`; its manual annotations are not regenerated automatically and may require reconciliation if predictions change. Existing results can be analyzed without retraining.

## Limitations

- One dataset and one partition configuration per strategy; no surrounding source-code or review context is supplied.
- Independently optimized classifiers prevent isolating representation effects; exact-text filtering does not address near-duplicates.
- McNemar's test assumes independent comment pairs; the project-level bootstrap is conditional on existing models and partitions, not retraining variability.
- Small annotated subgroups and an error-focused qualitative sample limit generalization.
- Expanded class-weight, ablation and hybrid experiments followed earlier test-result inspection and are exploratory. Statistical comparisons apply only to the primary pipelines.

## Attribution

D. Oliveira et al., “Understanding Code Understandability Improvements in Code Reviews,” *IEEE Transactions on Software Engineering*, vol. 51, no. 1, 2025. [DOI: 10.1109/TSE.2024.3453783](https://doi.org/10.1109/TSE.2024.3453783).

This is a separate educational classification study, not the original CODE-UP project. Consult the [original repository](https://github.com/codeupcrc/codeupcrc.github.io) for dataset attribution and reuse terms.
