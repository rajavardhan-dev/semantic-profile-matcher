# Semantic Profile Matcher & Recruitment Engine

An automated NLP pipeline built in Python to screen and match candidate profiles against unstructured job descriptions using contextual text embeddings instead of simple keyword lookups.

## 📊 Live System Demo
![Application Dashboard](images/dashboard_screenshot.png)

## 🚀 Features
* **Semantic Embeddings**: Uses HuggingFace's pre-trained `all-MiniLM-L6-v2` transformer model to interpret the true context of text.
* **Algorithmic Ranking**: Utilizes Scikit-Learn's Cosine Similarity matrix to rank candidates accurately.
* **Interactive UI**: Built with Streamlit for a fast, responsive data dashboard visualization.

## 🛠️ Tech Stack
* Python 3
* Streamlit
* Sentence-Transformers (NLP / Deep Learning Framework)
* Scikit-Learn
* Pandas

## 🏃‍♂️ How to Run Locally

1. Install the dependencies:
```bash
pip install -r requirements.txt
```

2. Run the Streamlit application:
```bash
streamlit run app.py
```
