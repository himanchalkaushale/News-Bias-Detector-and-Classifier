# 📰 News Bias Detection System

An end-to-end Machine Learning system that analyzes news articles for **Political Bias**, **Emotional Tone**, and **Dominant Topics**.

## 🚀 Problem Statement
In the age of information overload, news articles often carry inherent biases that frame narratives in specific ways. While "Fake News" detection focuses on factual veracity, **News Bias Detection** focuses on the *style, framing, and emotional language* used to influence readers.

This system differentiates itself by:
- Analyzing **political leaning** (Left/Center/Right).
- quantifying **emotional intensity** (Anger, Fear, Joy).
- Explaining results using **SHAP** (highlighting words that drive the bias prediction).
- Avoiding simple "True/False" labeling in favor of nuanced linguistic analysis.

## ⚠️ Limitations & Ethical Considerations
- **Not a Fact Checker**: This tool detects language patterns, not factual errors.
- **Probabilistic Nature**: Bias predictions are based on statistical patterns in the training data and may not capture subtle context.
- **Cultural Context**: The current models are optimized for Western/US English media environments.
- **Neutrality**: Articles labeled "Center" or "Neutral" may still contain subtle biases not captured by the model.

## 🛠️ System Architecture

1.  **Input**: User provides a URL.
2.  **Scraper**: `newspaper3k` extracts text and metadata.
3.  **Preprocessing**: Text cleaning, lemmatization (spaCy), and **Data Leakage Prevention** (removal of publisher names, authors, etc.).
4.  **Analysis Pipeline**:
    *   **Political Bias**: Logistic Regression on TF-IDF features (Unigrams + Bigrams). Explored via SHAP.
    *   **Emotional Tone**: VADER (compound sentiment) + NRCLex (emotion distribution).
    *   **Topic Modeling**: Non-Negative Matrix Factorization (NMF) to find dominant themes.
5.  **Visualization**: Streamlit Dashboard.

## 📂 Project Structure

```text
news-bias-detector/
├── app.py                  # Main Streamlit Application
├── data/
│   ├── models/             # Directory for saved ML models
│   └── sample_schema.csv   # Schema for training data
├── notebooks/              # Jupyter notebooks for exploration
├── src/                    # Source code modules
│   ├── scraper.py          # Article extraction
│   ├── preprocess.py       # Cleaning & Leakage prevention
│   ├── sentiment.py        # VADER & NRC Logic
│   ├── bias_classifier.py  # ML Model definition
│   ├── topic_model.py      # NMF Topic model
│   └── explainability.py   # SHAP & Highlighting
├── requirements.txt        # Dependencies
└── README.md               # Documentation
```

## 📊 Data Strategy
This system requires a dataset of labeled news articles for training the Political Bias Classifier.
**Recommended Public Datasets**:
- [AllSides Dataset](https://www.allsides.com/)
- [Media Bias Fact Check](https://mediabiasfactcheck.com/)
- [Kaggle: All the News](https://www.kaggle.com/datasets/snapcrack/all-the-news)

**Note**: To respect copyright and distribution terms, **data is not included in this repository**. Please download a labeled dataset (CSV) with columns `text` and `label` (Left/Center/Right) to train the model.

## 💻 Setup & Usage

### 1. Installation
```bash
git clone https://github.com/yourusername/news-bias-detector.git
cd news-bias-detector
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Run the Web App
```bash
streamlit run app.py
```
*Note: On first run, the app will show "Model not trained" until you train it with a dataset.*

### 3. Training the Model (Optional / Demo)
To train the model, you can use the `BiasClassifier` class in a notebook or script:
```python
from src.bias_classifier import BiasClassifier
clf = BiasClassifier()
clf.train(texts, labels) # texts: list of strings, labels: list of strings
clf.save('data/models')
```

## 📈 Model Evaluation
- **Political Bias**: Evaluated using Accuracy and F1-Score (Macro) on a held-out test set.
- **Explainability**: Validated using SHAP summary plots to ensure the model focuses on linguistic features rather than names/entities (Sanity Check).

## 🖼️ Screenshots
*(Add screenshots of the Streamlit app here)*

## 🤝 Contribution
Open for contributions! Please follow the `src` modular structure.
