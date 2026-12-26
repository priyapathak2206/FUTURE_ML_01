# Task 2: Support Ticket Classification

**Status:** Complete — Inspection, Preprocessing, TF-IDF Experiments & ML Evaluation Done

## Overview

This project is part of the **Future Interns Machine Learning Internship**. It aims to build a machine learning pipeline that automatically classifies customer support tickets by routing category (`queue`), ticket `type`, and urgency (`priority`) based on ticket text.

## Dataset Source, License & Selected File

- **Official Source:** [Tobi-Bueck/customer-support-tickets (Hugging Face)](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets)
- **License (Hugging Face):** `CC-BY-NC-4.0` (Creative Commons Attribution-NonCommercial 4.0)
- **Selected File:** `aa_dataset-tickets-multi-lang-5-2-50-version.csv` (single file; no versions merged)
- **Local Path:** `data/customer_support_tickets.csv` (`25,996,354` bytes; original CSV preserved unchanged)
- **Data Nature:** Synthetically generated multilingual customer support emails (English and German)

## Verified Dataset Details

### Shape, Languages & Duplicates
- **Full shape:** `28,587` rows × `16` columns
- **Languages:** English (`en`): **`16,338`** (`57.15%`) | German (`de`): **`12,249`** (`42.85%`) | Other/missing: `0`
- **English-only subset:** `16,338` rows × `16` columns
- **Exact full-row duplicates:** `0` (both full dataset and English-only subset)
- **Duplicate `subject` / `body` / `(subject, body)` pairs:** `0` in both full and English-only subsets
- **Data-generation `version` values in file:** `400` (`18,599`), `52` (`9,119`), `51` (`869`)

### Columns & Missing Values (Full Dataset)

| Column | Data Type | Missing Count | Missing (%) | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `subject` | `object` | 3,838 | 13.43% | `2,607` missing in English-only subset (`15.96%`) |
| `body` | `object` | 0 | 0.00% | No empty or whitespace-only values |
| `answer` | `object` | 7 | 0.02% | Agent response text (excluded from ticket-routing input features) |
| `type` | `object` | 0 | 0.00% | 4 classes |
| `queue` | `object` | 0 | 0.00% | 10 classes (target department) |
| `priority` | `object` | 0 | 0.00% | 3 classes (`medium`, `high`, `low`) |
| `language` | `object` | 0 | 0.00% | `en` / `de` |
| `version` | `int64` | 0 | 0.00% | Values: `400`, `52`, `51` |
| `tag_1` | `object` | 0 | 0.00% | Primary tag |
| `tag_2` – `tag_8` | `object` | 13 – 28,022 | 0.05% – 98.02% | Optional multi-tag slots |

*Rows where **both** `subject` and `body` are blank/missing: `0` (full and English-only).*

### English-Only Subset Label Distributions (`16,338` rows)

- **`queue` (10 classes, imbalance ratio `20.07×`):**
  - `Technical Support`: 4,737 (28.99%)
  - `Product Support`: 3,073 (18.81%)
  - `Customer Service`: 2,410 (14.75%)
  - `IT Support`: 1,942 (11.89%)
  - `Billing and Payments`: 1,595 (9.76%)
  - `Returns and Exchanges`: 820 (5.02%)
  - `Service Outages and Maintenance`: 664 (4.06%)
  - `Sales and Pre-Sales`: 513 (3.14%)
  - `Human Resources`: 348 (2.13%)
  - `General Inquiry`: 236 (1.44%)
- **`priority` (3 classes, imbalance ratio `1.96×`):**
  - `medium`: 6,618 (40.51%)
  - `high`: 6,346 (38.84%)
  - `low`: 3,374 (20.65%)
- **`type` (4 classes, imbalance ratio `3.85×`):**
  - `Incident`: 6,571 (40.22%)
  - `Request`: 4,665 (28.55%)
  - `Problem`: 3,397 (20.79%)
  - `Change`: 1,705 (10.44%)

### Text Length Summary (Non-Null Rows, English-Only)
- **`subject`:** `13,731` non-null — mean `43.61` chars (`5.69` words), median `42` chars (`5` words), max `234` chars (`29` words)
- **`body`:** `16,338` non-null — mean `367.89` chars (`53.86` words), median `377` chars (`55` words), max `1,147` chars (`168` words)

### Data Quality, Template & PII Observations
- **Unique openings:** `9,499` unique 6-word opening prefixes across `16,338` English bodies (top 10 prefixes cover `6.73%`), indicating varied wording with mild repetitive email greetings (`"Customer Support, I am reaching out"`, etc.).
- **Markup/placeholders in English `body`:** `518` rows (`3.17%`) contain `<...>` tokens (notably `<br>`: `1,105` occurrences, `<tel_num>`: `180`, `<acc_num>`: `39`, `<name>`: `8`, `<email>`: `2`); `136` rows (`0.83%`) contain `[...]` tokens; `0` contain `{...}` tokens. Some bodies also contain literal `\n\n` line-break characters.
- **PII pattern check (full dataset):** `0` email-like patterns and `1` phone-like pattern detected in `body`. Sample previews in the inspection notebook apply display-only redaction.
- **Synthetic label noise note:** During sample inspection, two very similar English inquiries about data analytics tools for investment optimization appeared under different queues (`IT Support` vs. `Billing and Payments`). This is worth keeping in mind when interpreting classification accuracy and confusion matrices in future phases.

## Text Preprocessing Methodology (Phase 3)

Performed in [notebooks/02_text_preprocessing.ipynb](./notebooks/02_text_preprocessing.ipynb) on the English-only subset (`language == "en"`), leaving `data/customer_support_tickets.csv` unmodified and preserving all original `queue` and `priority` labels verbatim.

- **Missing `subject` handling:** Because `body` has `0` missing values, no English ticket was dropped for missing `subject` (`2,607` rows retained and flagged with `subject_missing = True`).
- **Combined text column (`ticket_text`):** `subject + " " + body` when `subject` is present, or `body` alone when `subject` is missing (`0` blank rows, no `"nan"` strings).
- **Cleaning steps (`clean_text`):**
  1. `html.unescape()` for HTML entities (`0` detected in English subset; kept for robustness).
  2. Remove HTML formatting tags (`<br>`, `<br/>`, `<br />` detected in `343` rows → `0` remaining).
  3. Replace literal escaped line breaks/tabs (`\n` detected in `740` rows → `0` remaining) and actual whitespace with spaces.
  4. Lowercase normalization and curly apostrophe normalization.
  5. Map non-name semantic placeholders (`<tel_num>`, `[Tel Number]`, `[tel_num]` → `tel_num_token`; `<acc_num>` → `acc_num_token`; `<email>` → `email_token`; `[date]` → `date_token`; `[Your Company]` → `company_token`; `[current platform]` → `platform_token`) and strip generic signature-only name placeholders (`<name>`, `[Your Name]`, `[Name]`, `[Customer Name]`).
  6. Expand common English negation contractions (`don't` → `do not`, `can't` → `can not`, etc.) so negations (`not`, `no`, `never`, `nor`, `neither`) are explicitly preserved (`1,957` raw rows → `1,970` cleaned rows).
  7. Tokenize using **NLTK `3.9.2` (`TreebankWordTokenizer`)** — chosen over spaCy because NLTK is already installed, lightweight, beginner-friendly, and `TreebankWordTokenizer` runs 100% offline without needing `punkt_tab` or large spaCy models.
  8. Strip punctuation-only tokens while preserving alphanumeric tokens and negations; **general stopwords are intentionally retained** until Phase 4 vectorization.

### Preprocessing Results & Verification
- **Record counts:** `28,587` raw → `16,338` English-only (`12,249` German excluded) → **`16,338`** processed rows × `9` columns (`0` English rows dropped).
- **Quality checks on `data/processed_tickets.csv`:**
  - Missing values: **`0`** across all `9` columns
  - Empty `ticket_text` / `clean_text` / zero-token rows: **`0`**
  - Duplicate `ticket_text` rows: **`0`**
  - Duplicate `clean_text` rows: **`1`** (two 4-token rows both normalizing to `"several products are impacted"`, same label `Technical Support` / `high`)
  - Exact duplicate full rows: **`0`**
  - Label integrity: verified `queue` and `priority` match the original English subset **100%** verbatim.
- **Token count stats:** mean `58.92`, std `27.05`, min `2`, median `60`, 95th percentile `96`, max `175` tokens.
- **Trade-offs & information loss notes:** Lowercasing drops capitalization/acronym cues; removing `<br>` and `\n` removes paragraph breaks; stripping punctuation removes `!` and `?` urgency cues; non-negation contractions like `"I'm"` / `"I've"` split into `"i m"` / `"i ve"` under `TreebankWordTokenizer`; German tickets (`12,249`) are excluded from the English-only output.

## TF-IDF Feature Extraction Experiments (Phase 4)

Performed in [notebooks/03_tfidf_feature_extraction.ipynb](./notebooks/03_tfidf_feature_extraction.ipynb) using `clean_text` from `data/processed_tickets.csv` (unmodified) with **no classifiers trained and no predictions made**.

- **Raw vocabulary (`clean_text`):** `962,597` total whitespace tokens, `5,341` unique tokens (`902` hapax legomena = `16.89%`; `17` single-character tokens).
- **Leak-free stratified 80/20 splits (`random_state=42`):**
  - Separate stratified splits for **`queue`** and **`priority`**: Train `13,070` | Test `3,268` | Index overlap `0`.
  - Both occurrences of the single duplicate `clean_text` pair (`[3365, 3832]`) fell in the **train** partition for both splits.
  - Leakage audit (`C1_unigram_default`, `queue` split): `165` raw test-only terms unseen in training → **`0`** leaked into fitted vocabulary.
  - Every `TfidfVectorizer` was fit strictly on `X_train` and applied via `.transform(X_test)`.

### Configuration Comparison (`queue`-Stratified Split)

| Config | `ngram_range` | `min_df` | `max_df` | `max_features` | `sublinear_tf` | Vocab Size | Train Shape | Train Sparsity | Sparse CSR (MB) | Dense Equiv. (MB) | Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `C1_unigram_default` | `(1, 1)` | 1 | 1.0 | `None` | `False` | 4,901 | `(13,070, 4,901)` | 99.07% | 6.878 | 488.7 | 71.1× |
| `C2_unigram_min3_max090` | `(1, 1)` | 3 | 0.9 | `None` | `False` | 3,583 | `(13,070, 3,583)` | 98.73% | 6.857 | 357.3 | 52.1× |
| `C3_unigram_min3_max090_10k` | `(1, 1)` | 3 | 0.9 | `10000` | `False` | 3,583 | `(13,070, 3,583)` | 98.73% | 6.857 | 357.3 | 52.1× |
| `C4_bigram_min2` | `(1, 2)` | 2 | 1.0 | `None` | `False` | 46,158 | `(13,070, 46,158)` | 99.79% | 14.664 | 4,602.7 | 313.9× |
| `C5_bigram_min3_max090_20k` | `(1, 2)` | 3 | 0.9 | `20000` | `False` | 20,000 | `(13,070, 20,000)` | 99.54% | 13.864 | 1,994.3 | 143.8× |
| `C6_bigram_min3_max090_10k_subl` | `(1, 2)` | 3 | 0.9 | `10000` | `True` | 10,000 | `(13,070, 10,000)` | 99.13% | 13.020 | 997.2 | 76.6× |

*(Full metrics for the separate `priority`-stratified split are in [outputs/tfidf_experiment_report.txt](./outputs/tfidf_experiment_report.txt); e.g., `C5` gives `20,000` features, `99.54%` sparsity, `13.881 MB` sparse vs. `1,994.3 MB` dense.)*

### Key Findings from Term Analysis & Contraction Audit
- **Global vs. class-distinctive terms (`C5_bigram_min3_max090_20k`, train only):**
  - Because general stopwords were retained in Phase 3, global top mean TF-IDF terms are dominated by function words (`the`, `to`, `and`, `for`, `you`, `in`, `on`, `we`, `with`) alongside `data`, `security`, and `issue` — demonstrating why Phase 5 should test stopword filtering (keeping negations like `not`/`no`/`never`).
  - Class-distinctive terms (`mean_in_class - mean_out_of_class`) show clear signals: e.g., `Billing and Payments` (`billing`, `payment`, `subscription`, `charges`), `Human Resources` (`employee`, `onboarding`, `hr`), `Service Outages and Maintenance` (`outage`, `disruption`, `maintenance`), and `high` priority (`system`, `outage`, `critical`, `server`, `urgent`, `crashes`).
  - **Synthetic label quirk observed:** `Returns and Exchanges` strongly correlates with `returns`, `investment`, and `investment returns`, reflecting synthetic label generation in the dataset.
- **Contraction tokenization audit (no silent CSV edits):** Scikit-learn's default `token_pattern=r"(?u)\b\w\w+\b"` automatically drops 1-character fragments (`i`, `m`, `s`, `d`), leaving only minor 2-character fragments (`ve`: `150` tickets / `0.92%`; `re`: `32` tickets / `0.20%`; `ll`: `0`). Phase 5 can cleanly expand remaining non-negation contractions in the modeling pipeline (or A/B test both) without overwriting `data/processed_tickets.csv`.

## Machine Learning Classification Results (Phase 5)

Implemented in [notebooks/04_category_classification.ipynb](./notebooks/04_category_classification.ipynb) (`queue`, 10 classes) and [notebooks/05_priority_classification.ipynb](./notebooks/05_priority_classification.ipynb) (`priority`, 3 classes).

### Experimental Quality & Leakage Prevention
- **Separate stratified 80/20 splits** (`random_state=42`): Train `13,070` | Test `3,268` | Index overlap `0`.
- **No oversampling before splitting** and **no test-set peeking** during model selection or tuning.
- **`TfidfVectorizer` inside `sklearn.pipeline.Pipeline`**, ensuring vectorization fits strictly on training data (per fold during CV, and on `X_train` before final test scoring).
- **Model selection criterion:** 5-fold Stratified Cross-Validation **Macro F1 on the training set only**.
- **TF-IDF configs compared:** `unigram` (`(1, 1)`, `min_df=3`, `max_df=0.90`, `max_features=10,000`) and `bigram_20k` (`(1, 2)`, `min_df=3`, `max_df=0.90`, `max_features=20,000`).
- **Imbalance handling:** Evaluated `class_weight="balanced"` for `LogisticRegression` and `LinearSVC`. `MultinomialNB` does **not** support `class_weight`, so default `alpha=1.0` was used without passing it.
- **Attribution & License:** Dataset created by **Tobias Bück / Softoft** — [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets), licensed under **`CC-BY-NC-4.0`** (Creative Commons Attribution-NonCommercial 4.0). Tickets are **synthetically generated**.

### Task A: Category (`queue` — 10 Classes) Comparison (Sorted by Train CV Macro F1)

| Model | CV Macro F1 | Test Acc | Macro Prec | Macro Rec | Macro F1 | Weighted F1 | Train (s) | Pred (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`LinearSVC (balanced) \| bigram_20k`** | **0.6316** | **0.6487** | **0.6603** | **0.6679** | **0.6630** | **0.6483** | 2.4287 | 0.2281 |
| `LinearSVC (default) \| bigram_20k` | 0.6282 | 0.6536 | 0.7684 | 0.6068 | 0.6648 | 0.6529 | 2.1272 | 0.2873 |
| `LogisticRegression (balanced) \| bigram_20k` | 0.5016 | 0.5095 | 0.4832 | 0.5764 | 0.5150 | 0.5103 | 4.3129 | 0.2623 |
| `LinearSVC (default) \| unigram` | 0.4965 | 0.5309 | 0.6311 | 0.4738 | 0.5246 | 0.5273 | 2.3249 | 0.1327 |
| `LinearSVC (balanced) \| unigram` | 0.4832 | 0.5058 | 0.4679 | 0.5650 | 0.4998 | 0.5087 | 2.1191 | 0.1162 |
| `LogisticRegression (balanced) \| unigram` | 0.4089 | 0.4232 | 0.3927 | 0.5101 | 0.4166 | 0.4288 | 2.1328 | 0.1214 |
| `LogisticRegression (default) \| bigram_20k` | 0.3678 | 0.5101 | 0.7492 | 0.3447 | 0.3821 | 0.4818 | 6.1035 | 0.2389 |
| `LogisticRegression (default) \| unigram` | 0.3551 | 0.4676 | 0.6759 | 0.3282 | 0.3654 | 0.4440 | 2.4464 | 0.1221 |
| `MultinomialNB \| unigram` | 0.2042 | 0.4009 | 0.5839 | 0.2190 | 0.2164 | 0.3428 | 0.5235 | 0.1208 |
| `MultinomialNB \| bigram_20k` | 0.1853 | 0.4018 | 0.4751 | 0.2085 | 0.1991 | 0.3353 | 1.2578 | 0.2308 |
| `Dummy (most_frequent) \| baseline` | 0.0450 | 0.2898 | 0.0290 | 0.1000 | 0.0449 | 0.1302 | 1.3438 | 0.3820 |

- **Selected best `queue` model (by Train CV Macro F1):** **`LinearSVC (balanced) | bigram_20k`**
- **Bigram impact:** Adding bigrams lifted `LinearSVC (balanced)` CV Macro F1 from `0.4832` → **`0.6316`** (`+0.1484`).
- **Minority-class analysis:** `MultinomialNB` scored `0.0000` F1 on the 3 smallest classes (`General Inquiry`, `Human Resources`, `Sales and Pre-Sales`). Using `class_weight="balanced"` lifted `LogisticRegression` Macro F1 from `0.3821` → `0.5150`, and lifted `LinearSVC (balanced)` Macro Recall from `0.6068` → `0.6679` (with `General Inquiry` F1 = **`0.7045`**, `Service Outages and Maintenance` F1 = **`0.7569`**, `Billing and Payments` F1 = **`0.8456`**).

### Task B: Priority (`priority` — 3 Classes) Comparison (Sorted by Train CV Macro F1)

| Model | CV Macro F1 | Test Acc | Macro Prec | Macro Rec | Macro F1 | Weighted F1 | Train (s) | Pred (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`LinearSVC (balanced) \| bigram_20k`** | **0.6392** | **0.6744** | **0.6663** | **0.6632** | **0.6647** | **0.6741** | 1.8221 | 0.2176 |
| `LinearSVC (default) \| bigram_20k` | 0.6372 | 0.6796 | 0.6842 | 0.6537 | 0.6639 | 0.6769 | 1.9432 | 0.2584 |
| `LogisticRegression (balanced) \| bigram_20k` | 0.5823 | 0.6111 | 0.5992 | 0.6121 | 0.6030 | 0.6130 | 1.9971 | 0.2261 |
| `LogisticRegression (default) \| bigram_20k` | 0.5463 | 0.6141 | 0.6332 | 0.5646 | 0.5728 | 0.6015 | 2.2252 | 0.2335 |
| `LinearSVC (balanced) \| unigram` | 0.5272 | 0.5606 | 0.5462 | 0.5508 | 0.5482 | 0.5612 | 1.2416 | 0.1011 |
| `LinearSVC (default) \| unigram` | 0.5247 | 0.5655 | 0.5616 | 0.5310 | 0.5382 | 0.5593 | 1.2661 | 0.1304 |
| `LogisticRegression (balanced) \| unigram` | 0.5022 | 0.5251 | 0.5170 | 0.5310 | 0.5186 | 0.5279 | 0.8316 | 0.1160 |
| `LogisticRegression (default) \| unigram` | 0.4854 | 0.5435 | 0.5564 | 0.4938 | 0.4978 | 0.5287 | 0.9301 | 0.1016 |
| `MultinomialNB \| bigram_20k` | 0.3910 | 0.5150 | 0.6389 | 0.4382 | 0.4023 | 0.4656 | 1.0620 | 0.2137 |
| `MultinomialNB \| unigram` | 0.3849 | 0.4920 | 0.5762 | 0.4239 | 0.4004 | 0.4531 | 0.4098 | 0.0953 |
| `Dummy (most_frequent) \| baseline` | 0.1922 | 0.4051 | 0.1350 | 0.3333 | 0.1922 | 0.2336 | 0.9538 | 0.1886 |

- **Selected best `priority` model (by Train CV Macro F1):** **`LinearSVC (balanced) | bigram_20k`**
- **Minority-class (`low`) recall:** `MultinomialNB` achieved only `0.04` recall on `low`, whereas `LinearSVC (balanced) | bigram_20k` achieved balanced recall across all tiers (`high`: `0.71`, `medium`: `0.68`, `low`: `0.60`).

### Label-Noise Audit & Limitations
- **Cross-label similarity (`queue` train set, `bigram_20k` cosine similarity):** `4` tickets (`0.03%`) had a different-queue nearest neighbor with similarity `>= 0.80` (`2` at `>= 0.85`, `0` at `>= 0.90`). Top conflicting pair reached **`sim = 0.8928`** (`Service Outages and Maintenance` vs. `Billing and Payments`, both asking about digital strategies enhancing brand growth), alongside hospital security breaches labeled `Product Support` vs. `Human Resources` (`sim = 0.8214`).
- **Additional limitations:** Synthetic phrasing/labels (not real production logs); `20.07×` `queue` imbalance; English-only subset (`12,249` German rows excluded); loss of punctuation (`!`/`?`), capitalization, and minor contraction remnants (`ve`, `re`); classical TF-IDF linear/Naive Bayes models only.

## Folder Structure & Outputs

| Path | Description |
| :--- | :--- |
| [data/customer_support_tickets.csv](./data/customer_support_tickets.csv) | Original downloaded CSV (`25,996,354` bytes, unmodified) |
| [data/processed_tickets.csv](./data/processed_tickets.csv) | Preprocessed English-only tickets (`16,338` rows × `9` columns, unmodified) |
| [notebooks/01_dataset_inspection.ipynb](./notebooks/01_dataset_inspection.ipynb) | Executed inspection notebook |
| [notebooks/02_text_preprocessing.ipynb](./notebooks/02_text_preprocessing.ipynb) | Executed preprocessing notebook |
| [notebooks/03_tfidf_feature_extraction.ipynb](./notebooks/03_tfidf_feature_extraction.ipynb) | Executed TF-IDF experiment notebook |
| [notebooks/04_category_classification.ipynb](./notebooks/04_category_classification.ipynb) | Executed 10-class `queue` classification notebook (with label-noise audit) |
| [notebooks/05_priority_classification.ipynb](./notebooks/05_priority_classification.ipynb) | Executed 3-class `priority` classification notebook |
| [outputs/dataset_inspection_report.txt](./outputs/dataset_inspection_report.txt) | Plain-text dataset inspection report |
| [outputs/text_preprocessing_report.txt](./outputs/text_preprocessing_report.txt) | Plain-text text preprocessing report |
| [outputs/tfidf_experiment_report.txt](./outputs/tfidf_experiment_report.txt) | Plain-text TF-IDF experiment report |
| [outputs/category_model_comparison.csv](./outputs/category_model_comparison.csv) | Metrics table across 11 `queue` pipelines |
| [outputs/priority_model_comparison.csv](./outputs/priority_model_comparison.csv) | Metrics table across 11 `priority` pipelines |
| [outputs/category_model_performance.png](./outputs/category_model_performance.png) | Accuracy / Macro F1 / Weighted F1 comparison chart (`queue`) |
| [outputs/priority_model_performance.png](./outputs/priority_model_performance.png) | Accuracy / Macro F1 / Weighted F1 comparison chart (`priority`) |
| [outputs/category_confusion_matrices.png](./outputs/category_confusion_matrices.png) | Normalized confusion matrices across 4 key `queue` models |
| [outputs/priority_confusion_matrices.png](./outputs/priority_confusion_matrices.png) | Normalized confusion matrices across 4 key `priority` models |
| [outputs/model_evaluation_report.txt](./outputs/model_evaluation_report.txt) | Consolidated Phase 5 evaluation, label-noise, license, and limitations report |

## Current Progress

- [x] Dataset selection and download (`aa_dataset-tickets-multi-lang-5-2-50-version.csv`)
- [x] Data inspection and EDA report
- [x] Text preprocessing (English subset, NLTK `TreebankWordTokenizer`)
- [x] TF-IDF feature extraction experiments
- [x] Model training, cross-validation, evaluation & confusion matrices (`queue` and `priority`)

## Technologies

- Python 3.12
- Jupyter Notebook (`nbformat`, `nbclient`, `ipykernel`)
- Pandas
- NumPy
- NLTK (`3.9.2`, `TreebankWordTokenizer`)
- Scikit-learn (`Pipeline`, `TfidfVectorizer`, `StratifiedKFold`, `DummyClassifier`, `MultinomialNB`, `LogisticRegression`, `LinearSVC`)
- Matplotlib
- Seaborn
