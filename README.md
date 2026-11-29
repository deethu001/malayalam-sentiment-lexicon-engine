# Malayalam Sentiment Lexicon Engine

A Python-based project for curating Malayalam product reviews, validating Malayalam text, building a sentiment lexicon, predicting review polarity, and visualizing sentiment-related patterns.

The project is developed as part of **Project 06: Malayalam Product Review Sentiment Lexicon Curation & Polarity Classifier**.

**Repository:** [malayalam-sentiment-lexicon-engine](https://github.com/deethu001/malayalam-sentiment-lexicon-engine)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [System Workflow](#system-workflow)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Installation and Setup](#installation-and-setup)
- [Running the Current Pipeline](#running-the-current-pipeline)
- [Implemented Modules and Questions](#implemented-modules-and-questions)
- [Visualizations](#visualizations)
- [Current Dataset Results](#current-dataset-results)
- [Team Members and Responsibilities](#team-members-and-responsibilities)
- [Git and Collaboration Workflow](#git-and-collaboration-workflow)
- [Current Status and Future Work](#current-status-and-future-work)
- [References](#references)

---

## Project Overview

Sentiment analysis is the process of identifying the opinion or emotional polarity expressed in a piece of text. Product reviews are useful for understanding customer experiences, but analysing reviews written in Malayalam can be challenging because of the language's Unicode representation, spelling variations, and limited availability of language-specific resources.

This project develops a Malayalam sentiment lexicon from labelled product reviews. It first validates and cleans the raw review data. The analysis module then calculates token-level sentiment information using document frequencies and Laplace-smoothed log-odds. Review-level sentiment scores are used to predict positive, negative, or neutral polarity. Statistical analysis and visualizations help explore the resulting lexicon and dataset.

The project uses a lexicon-based approach with Python, NumPy, and Pandas rather than relying on a pre-trained deep-learning sentiment model.

---

## Objectives

1. Read Malayalam product reviews from a CSV dataset.
2. Validate required fields, Malayalam Unicode characters, Malayalam character ratio, and sentiment labels.
3. Reject invalid records and maintain an audit log explaining why records were rejected.
4. Normalize and prepare valid review text for analysis.
5. Calculate token document frequencies for positive, negative, and neutral reviews.
6. Build a sentiment lexicon using Laplace-smoothed log-odds.
7. Calculate review-level sentiment scores and predict polarity.
8. Apply NumPy and Pandas techniques for verification, statistical analysis, and domain-wise summaries.
9. Create static visualizations and an interactive Plotly lexicon dashboard.

---

## Dataset

The project uses the Malayalam subset of the **IndicSentiment** dataset.

| Property | Details |
|---|---|
| Dataset | AI4Bharat IndicSentiment |
| Language | Malayalam |
| Input File | `data/raw/indic_sentiment_malayalam_raw.csv` |
| Input Fields | `review_text`, `domain`, `label` |
| Sentiment Labels | `positive`, `negative`, `neutral` |

The ingestion module creates the additional fields `token_count` and `char_count` in the cleaned CSV.

Dataset source: [AI4Bharat IndicSentiment on Hugging Face](https://huggingface.co/datasets/ai4bharat/IndicSentiment)

Please follow the dataset's own licence and usage conditions when redistributing or publishing the data.

---

## System Workflow

```mermaid
flowchart TD
    A["Raw Malayalam review CSV"] --> B["Data ingestion and validation"]
    B --> C{"Record valid?"}
    C -->|Yes| D["Normalize and prepare review"]
    C -->|No| E["Record rejection reason in audit log"]
    D --> F["Clean CSV"]
    F --> G["Tokenization and feature extraction"]
    G --> H["Sentiment lexicon using log-odds"]
    H --> I["Review-level sentiment score"]
    I --> J["Predicted polarity"]
    H --> K["Lexicon and token analysis"]
    J --> L["Statistical analysis"]
    K --> M["Visualizations and dashboard"]
    L --> M
```

**Note:** The diagram represents the overall project workflow and implemented modules. The current `run_pipeline.py` command executes the ingestion stage only. The analysis and visualization modules are implemented separately and are not yet invoked by that CLI script.

---

## Project Structure

```text
malayalam-sentiment-lexicon-engine/
│
├── data/
│   ├── raw/
│   │   └── indic_sentiment_malayalam_raw.csv
│   └── processed/
│       ├── clean_malayalam_sentiment.csv
│       └── audit.log
│
├── reports/
│   ├── figures/
│   │   └── correlation_heatmap.png
│   └── sentiment_ingestion_audit.log
│
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── analyzer.py
│   └── visualizer.py
│
├── run_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

Generated files may not appear in a fresh clone until the corresponding commands have been run. Some generated data and figures are also excluded from Git through `.gitignore`.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical calculations, arrays, log-odds, and least-squares regression |
| Pandas | CSV processing, data manipulation, grouping, pivoting, and analysis |
| Matplotlib | Static plots |
| Seaborn | Violin plots and heatmaps |
| Plotly | Interactive sentiment lexicon dashboard |
| Git | Version control |
| GitHub | Repository hosting and team collaboration |
| Jupyter | Interactive development and experimentation |

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/deethu001/malayalam-sentiment-lexicon-engine.git
cd malayalam-sentiment-lexicon-engine
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Git Bash, macOS, or Linux:**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

| Package | Usage |
|---|---|
| `numpy` | Numerical operations |
| `pandas` | Data processing and analysis |
| `matplotlib` | Static plotting |
| `seaborn` | Statistical visualization |
| `plotly` | Interactive dashboard |
| `jupyter` | Notebook environment |

---

## Running the Current Pipeline

The current command-line script runs the **data ingestion and validation stage**.

```bash
python run_pipeline.py --input data/raw/indic_sentiment_malayalam_raw.csv --output-dir data/processed --report-dir reports
```

### Command-Line Arguments

| Argument | Description |
|---|---|
| `--input` | Path to the raw CSV file |
| `--output-dir` | Directory in which the cleaned CSV is saved |
| `--report-dir` | Directory in which the ingestion audit log is saved |

The script creates the output directories when necessary and produces:

| Output File | Description |
|---|---|
| `data/processed/clean_malayalam_sentiment.csv` | Contains valid cleaned review records |
| `reports/sentiment_ingestion_audit.log` | Contains the ingestion audit log |

### Example of the Verified Ingestion Result

```text
--STARTING PIPELINE--
Reading raw data from: data/raw/indic_sentiment_malayalam_raw.csv
Starting ingestion from data/raw/indic_sentiment_malayalam_raw.csv...
Ingestion Summary

Total Rows processed: 1000
Valid Rows: 998
Rejected Rows: 2
  INVALID_LABEL: 2
---PIPELINE COMPLETED---
```

The observed result is 998 valid records and 2 rejected records. Both rejected records have invalid or missing sentiment labels.

---

## Implemented Modules and Questions

The project tasks are organized around the questions in the Project 06 specification.

### Module 1: Data Ingestion — Q1 and Q2

**File:** `src/ingestion.py`

| Question | Implemented Functionality |
|---|---|
| Q1–Q2 | Checks required columns, validates Malayalam text and sentiment labels, normalizes text, cleans records, generates token and character counts, and maintains an audit log. |

Implemented functionality:

- Checks for the required columns: `review_text`, `domain`, and `label`.
- Checks whether review text is empty.
- Detects Malayalam Unicode characters in the range U+0D00–U+0D7F.
- Calculates the Malayalam character ratio and applies a minimum threshold.
- Checks sentiment labels against `positive`, `negative`, and `neutral`.
- Checks for invalid UTF-8 replacement characters.
- Normalizes valid review text using Unicode NFC normalization.
- Creates `token_count` and `char_count`.
- Saves valid records to a cleaned CSV.
- Records rejected rows and their reasons in an audit log.

The ingestion code distinguishes fatal input problems from individual row-validation problems. A bad row can be rejected and logged without stopping the processing of the remaining records.

---

### Module 2: Sentiment Analysis — Q3 to Q9

**File:** `src/analyzer.py`

| Question | Implemented Functionality |
|---|---|
| Q3 | Defines the sentiment engine class, loads the cleaned CSV, and builds the lexicon. |
| Q4 | Calculates Laplace-smoothed log-odds and verifies the result using `numpy.allclose()`. |
| Q5 | Uses Boolean masks to identify strongly positive and negative tokens and checks set overlap. |
| Q6 | Uses `numpy.linalg.lstsq()` for an OLS analysis of absolute sentiment strength against review token and character counts. |
| Q7 | Uses Pandas grouping and aggregation to examine review statistics and label distribution. |
| Q8 | Creates domain-wise sentiment crosstabs and pivot tables. |
| Q9 | Uses `pandas.melt()` to reshape token counts and identify top tokens by sentiment class. |

#### Lexicon Calculation

The lexicon uses token document frequency: a token is counted at most once per review for its sentiment class.

The positive-versus-negative log-odds score is calculated using Laplace smoothing:

\[
\text{log-odds}(t)=
\log\left(\frac{P_t+\alpha}{P+\alpha V}\right)
-
\log\left(\frac{N_t+\alpha}{N+\alpha V}\right)
\]

| Symbol | Meaning |
|---|---|
| \(P_t\) | Positive document frequency of token \(t\) |
| \(N_t\) | Negative document frequency of token \(t\) |
| \(P\) | Total positive token document frequencies |
| \(N\) | Total negative token document frequencies |
| \(V\) | Vocabulary size |
| \(\alpha\) | Laplace smoothing parameter |

A positive score indicates an association with positive reviews, while a negative score indicates an association with negative reviews. The implementation rejects a non-positive smoothing value.

---

### Module 3: Visualization — Q10 to Q12

**File:** `src/visualizer.py`

| Question | Function | Purpose |
|---|---|---|
| Q10 | `plot_top_tokens()` | Displays the strongest positive and negative tokens using horizontal bar charts. |
| Q11 | `plot_violin_and_confusion()` | Displays review token-count distributions by actual sentiment and an annotated confusion matrix. |
| Additional | `plot_correlation_heatmap()` | Displays correlations among numerical columns in the sentiment DataFrame. |
| Q12 | `write_dashboard()` | Creates an interactive Plotly scatter plot of token frequency against log-odds. |

The top-token chart separates positive and negative tokens using the sign of their log-odds values. The dashboard includes token hover information and can be opened in a web browser.

For Malayalam text to render correctly in Matplotlib, a compatible Malayalam font file may need to be configured.

---

## Visualizations

| Visualization | Description |
|---|---|
| Top Positive and Negative Tokens | Compares Malayalam tokens by their log-odds scores. |
| Violin Plot | Shows the distribution of review token counts across sentiment labels. |
| Confusion Matrix | Compares actual labels with predicted polarity. |
| Correlation Heatmap | Shows relationships among numerical features. |
| Interactive Lexicon Dashboard | Explores token frequency and log-odds with token-level hover details. |

The functions are available in `src/visualizer.py`. The current CLI script does not yet call these functions automatically.

---

## Current Dataset Results

The latest ingestion audit in the shared project folder records the following result:

| Measure | Result |
|---|---:|
| Total Input Rows | 1,000 |
| Valid Rows | 998 |
| Rejected Rows | 2 |
| Ingestion Success Rate | 99.8% |
| Rejection Reason | `INVALID_LABEL` |
| Number Rejected for Invalid/Missing Labels | 2 |

The cleaned CSV contains these columns:

| Column | Description |
|---|---|
| `review_text` | Cleaned Malayalam review text |
| `domain` | Product domain |
| `label` | Sentiment label |
| `token_count` | Number of tokens in the review |
| `char_count` | Number of characters in the review |

These figures describe the current ingestion run. Analysis and visualization results should be added here after the corresponding functions have been run and their outputs verified.

---

## Team Members and Responsibilities

The team responsibilities follow the three-student lab workflow.

| Team Member | GitHub Username | Responsibility | Project Questions |
|---|---|---|---|
| Deethu P (Team Lead) | `deethu001` | Repository setup, data ingestion, pipeline development and integration | Q1–Q2 |
| Nandakrishnan T V | `nandakrishancs26` | Sentiment analysis, lexicon generation and statistical analysis | Q3–Q9 |
| Alna Soni | `alnacs26` | Static visualizations and interactive dashboard development | Q10–Q12 |

### GitHub Contribution Snapshot

The contribution screenshot shared with the project shows:

| GitHub Username | Commits | Additions | Deletions |
|---|---:|---:|---:|
| `deethu001` | 7 | 2,239 | 1,037 |
| `nandakrishancs26` | 6 | 210 | 21 |
| `alnacs26` | 6 | 256 | 73 |

These are the figures visible in the shared GitHub contribution screenshot. They are a contribution snapshot, not a substitute for the detailed commit and pull-request history.

---

## Git and Collaboration Workflow

The team uses Git and GitHub to work on separate features and integrate changes through pull requests.

### Feature Branches

| Branch | Purpose |
|---|---|
| `feature/ingestion` | Data validation and cleaning |
| `feature/analysis` | Lexicon generation and statistical analysis |
| `feature/visualization` | Charts and interactive dashboard |
| `feature/pipeline` | Integration of the project stages |

### Collaboration Practices

- Work on feature branches instead of directly changing `main`.
- Make small, descriptive commits.
- Open pull requests for feature integration.
- Review another team member's pull request.
- Address review comments before merging.
- Resolve merge conflicts and keep the final `main` branch synchronized.

For the final submission, add a detailed contributor log with actual commit links, pull-request numbers, reviewers, and merge status.

---

## Current Status and Future Work

### Implemented in the Shared Project Files

- Malayalam Unicode and text validation.
- Label and domain validation.
- Rejected-row audit logging.
- Cleaned CSV generation.
- `MalayalamSentimentEngine` class.
- Laplace-smoothed log-odds lexicon generation.
- Log-odds verification, prediction, and extreme-token selection.
- OLS, domain-wise summaries, crosstab, pivot table, and long-format token analysis.
- Positive/negative token bar chart.
- Violin plot and confusion matrix.
- Correlation heatmap.
- Interactive Plotly dashboard function.

### Remaining Integration and Documentation Work

- Connect the analysis and visualization stages to `run_pipeline.py` so one command runs the complete workflow.
- Verify the complete end-to-end execution on the current 1,000-row dataset.
- Generate and verify all final figures and the interactive dashboard from the actual dataset.
- Add the development notebook if required for the submission.
- Prepare the project report and document final findings.
- Complete the contributor commit and pull-request log with actual GitHub links.

---

## References

1. AI4Bharat, **IndicSentiment Dataset**: https://huggingface.co/datasets/ai4bharat/IndicSentiment
2. **Project 06: Malayalam Product Review Sentiment Lexicon Curation & Polarity Classifier** — course project specification.
3. **Hands-on Lab: Three Students, One Repo** — team Git workflow and implementation guide.

---

*This README describes the files and implementation present in the shared project archive at the time it was prepared. Update the results, generated-output list, and collaboration log after verifying the final integrated version.*