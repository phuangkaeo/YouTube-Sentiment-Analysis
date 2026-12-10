# How people feel about Meta AI glasses

A sentiment analysis of **37,703 YouTube comments** (English and French) about Meta's AI glasses, from October 2023 to December 2026. The comments are collected with the YouTube Data API, labelled with a multilingual sentiment model, grouped by topic, and explored in a Power BI report (a cover and 4 pages).

![Overview page of the Power BI report](Report/screenshots/01-overview.png)

## Key findings

- **About half of the comments are negative** (49% negative, 27% neutral, 24% positive).
- **English comments are more negative than French ones**: 52% vs 43% negative. French comments are less negative on every topic except accessibility.
- **Privacy is the most negative topic**: about 3 in 4 comments about privacy and surveillance are negative, closely followed by using the glasses at work and in public places.
- **One viral video shapes the picture**: a video of a shoplifter filmed with the glasses brings almost 5,000 comments, 77% of them negative. Without it, the negative share drops from 49% to 45%.

## The report

| Page | What it shows |
|---|---|
| **Cover** | Title, scope and the key numbers |
| **Overview** | Sentiment split by language, comments per month, negative share by topic, the most-commented videos |
| **English vs French** | Both audiences side by side: negative share, topics they talk about, how negative each topic is |
| **What people say** | Word cloud coloured by tone, top words in negative and positive comments, most-liked comments |
| **Model check** | How far the sentiment model can be trusted: agreement, confusion matrix, F1 and kappa |

## How the Power BI report is built

**Cover**

![Cover page](Report/screenshots/00-cover.png)

**English vs French**

![English vs French page](Report/screenshots/02-english-vs-french.png)

**What people say**

![What people say page](Report/screenshots/03-what-people-say.png)

**Model check**

![Model check page](Report/screenshots/04-model-check.png)

### Data model

A star schema built from the pipeline's Parquet files:

| Table | Role |
|---|---|
| `fact_comments` | One row per comment: date, language, likes, sentiment label and score |
| `dim_videos` | Video title, channel, publication date |
| `dim_date` | Calendar, with a sorted month label for the charts |
| `bridge_comment_themes` | Comment to topic (a comment can have several topics), filters in both directions |
| `bridge_comment_words` | Comment to word, for the word cloud and top-word charts |
| `model_metrics`, `confusion_matrix` | Model test results by slice (overall, English, French) |

All measures live in a separate `_measures` table.

### DAX highlights

- **Core measures:** `Total Comments`, `% Negative`, `% Positive`, `Avg Sentiment Score`, and `Like-Weighted Sentiment` (each comment weighted by its likes).
- **Topic share:** each topic's share of all topic mentions within a language, so English and French add up to 100% each and can be compared.
- **Confidence range:** the Wilson 95% interval, computed in DAX, shows that 60% agreement on 100 test comments really means somewhere between 50% and 69%.
- **Dynamic text:** labels such as "58% negative in English" change with the language filter.
- **HTML measures:** DAX builds HTML and SVG for the Top videos list (progress rings), the most-liked comment cards, the language rings and the scores card.

### Visuals

- **[Deneb](https://deneb-viz.github.io/) (Vega-Lite):** stacked monthly bars with rounded segments, topic bars with a track, English vs French grouped bars, the topic-share heatmap, the top-word bars and the confusion matrix.
- **Deneb (Vega):** the word cloud, coloured by the tone of the comments that use each word, with its own legend.
- **HTML Content:** the Top videos list, comment cards and SVG rings.
- **Native visuals:** donut charts with a centre value, gauges, cards, button slicers and page navigation buttons.

### Design and interactions

- Page backgrounds designed in Affinity on a 1280 × 720 grid (20 columns, 8 rows), plus a custom Power BI theme.
- One colour code across the report: red for negative, light blue for positive, lavender for neutral, blue for English, lime for French.
- Button slicers for language and year, a "Clear filters" button, and a custom side menu with icons.
- Edit interactions and sync slicers keep each page honest: the English vs French page always shows both languages, and the model test is not affected by the filters.

## How it works

```
YouTube Data API  →  collect  →  clean  →  sentiment model  →  topics & words  →  Power BI
```

| Step | Script | What it does |
|---|---|---|
| 1. Find videos | `src/discover.py` | Searches YouTube with English and French queries, filters out off-topic videos (gaming "Meta", plain Ray-Ban, VR headsets) |
| 2. Collect comments | `src/scrape_comments.py` | Downloads comments and replies, resumable if the daily API quota runs out |
| 3. Clean | `src/clean_export.py` | Removes duplicates, detects the language, anonymises authors (salted hash, no names stored) |
| 4. Sentiment and topics | `src/analyze_sentiment.py` | Labels each comment Negative / Neutral / Positive with [`cardiffnlp/twitter-xlm-roberta-base-sentiment`](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment) and tags topics with keyword rules |
| 5. Check the model | `src/evaluate_sentiment.py` | Compares the model with a labelled test set of 100 comments |
| 6. Words | `src/export_words.py` | Splits comments into words (English and French stop words removed) for the word charts |

The outputs form a star schema for Power BI: one comments table, videos and dates as dimensions, and bridge tables for topics and words.

## How reliable is the model?

The model was tested on **100 comments** (50 English, 50 French):

| | Overall | English | French |
|---|---|---|---|
| Agreement | **60%** (likely 50–69%) | 68% | 52% |
| Macro F1 | 0.61 | 0.69 | 0.52 |
| Cohen's kappa | 0.40 | 0.52 | 0.28 |

**Important:** the test labels were made by an AI (Claude), not by people, so this measures how much two AI systems agree, not true accuracy. The model is weaker on French, often reads calm negative comments as neutral, and misses sarcasm. Next step: label the 100 test comments by hand.

## Limitations

- YouTube commenters are not a representative sample of consumers.
- Topics come from keyword rules, so a comment can be missed or tagged wrongly.
- A few viral videos weigh heavily on the totals (see the findings).

## Data and privacy

The comment data is **not included** in this repository. YouTube's API terms do not allow republishing it, and the comments belong to their authors. No author names are stored: authors are replaced by a salted hash. Only the code and screenshots of the report are published. To reproduce the analysis, run the pipeline with your own API key.

This is an independent analysis of public comments, not affiliated with Meta or YouTube.

## Run it yourself

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item config\.env.example .env      # then add your YouTube API key and a salt

python -m src.discover --tiers 1,2
python -m src.scrape_comments
python -m src.clean_export
python -m src.analyze_sentiment
python -m src.evaluate_sentiment
python -m src.export_words
```

The scripts write their outputs to `data/powerbi/`, ready to load into Power BI. Tests: `python -m unittest discover -s tests -v`.

## Tools

Python (pandas, transformers, NLTK) · Hugging Face XLM-RoBERTa · Power BI (DAX, Deneb with Vega and Vega-Lite, HTML Content) · Affinity

AI coding assistants helped write parts of the pipeline. I reviewed each step, and designed and built the Power BI report myself.

## Author

**Phichet Phuangkaeo**, M1 MIADS student at IAE Lille. Portfolio project, December 2026.
