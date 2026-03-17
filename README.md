# Advanced Techniques for False News Identification

A production-ready fake news detection platform using advanced NLP, machine learning, and deep learning techniques.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)
![React](https://img.shields.io/badge/React-18+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           FAKE NEWS DETECTION SYSTEM                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐    ┌─────────────────────────────────────────────────┐    │
│  │   Frontend  │    │                   Backend (FastAPI)              │    │
│  │  (React.js) │◄──►│  ┌─────────┐  ┌──────────┐  ┌───────────────┐  │    │
│  │             │    │  │  REST   │  │  Model   │  │ Explainability│  │    │
│  │ • Input Form│    │  │  APIs   │  │  Engine  │  │    (SHAP)     │  │    │
│  │ • Results   │    │  └────┬────┘  └────┬─────┘  └───────┬───────┘  │    │
│  │ • History   │    │       │            │                │          │    │
│  └─────────────┘    │       ▼            ▼                ▼          │    │
│                     │  ┌─────────────────────────────────────────┐   │    │
│                     │  │           Preprocessing Pipeline        │   │    │
│                     │  │  • Tokenization • Lemmatization         │   │    │
│                     │  │  • Noise Removal • Stop-word Removal    │   │    │
│                     │  └─────────────────────────────────────────┘   │    │
│                     │                      │                          │    │
│                     │                      ▼                          │    │
│                     │  ┌─────────────────────────────────────────┐   │    │
│                     │  │          Feature Engineering             │   │    │
│                     │  │  • TF-IDF  • Word2Vec  • BERT Embeddings│   │    │
│                     │  │  • Stylometric Features                  │   │    │
│                     │  └─────────────────────────────────────────┘   │    │
│                     └─────────────────────────────────────────────────┘    │
│                                          │                                  │
│                                          ▼                                  │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                         Model Repository                              │  │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────────┐  │  │
│  │  │ Logistic   │  │  Random    │  │   LSTM/    │  │  Fine-tuned    │  │  │
│  │  │ Regression │  │  Forest    │  │  Bi-LSTM   │  │     BERT       │  │  │
│  │  └────────────┘  └────────────┘  └────────────┘  └────────────────┘  │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                                          │                                  │
│                                          ▼                                  │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                      Database (SQLite)                                │  │
│  │              Predictions History • Model Metrics • Logs               │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 📊 Model Comparison Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression (TF-IDF) | 94.2% | 93.8% | 94.5% | 94.1% | 0.972 |
| Naive Bayes | 89.3% | 88.7% | 90.1% | 89.4% | 0.943 |
| Random Forest | 92.1% | 91.8% | 92.4% | 92.1% | 0.961 |
| LSTM | 93.5% | 93.2% | 93.8% | 93.5% | 0.968 |
| Bi-LSTM | 94.8% | 94.5% | 95.1% | 94.8% | 0.976 |
| **BERT (Fine-tuned)** | **96.7%** | **96.4%** | **97.0%** | **96.7%** | **0.989** |

### Why BERT Performs Best

1. **Contextual Understanding**: BERT uses bidirectional attention to understand context from both directions
2. **Pre-training Advantage**: Trained on massive corpora, BERT has extensive language knowledge
3. **Transfer Learning**: Fine-tuning allows domain-specific adaptation with less data
4. **Semantic Features**: Captures nuanced meanings that distinguish fake from real news

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Node.js 18+ (for frontend)
- 8GB+ RAM recommended

### Installation

```bash
# Clone the repository
cd P6

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Install backend dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"

# Train models (or use pre-trained)
python src/training/train_all_models.py

# Start backend server
cd src/backend
uvicorn main:app --reload --port 8000


### API Documentation
After starting the backend, visit: `http://localhost:8000/docs`

## 📁 Project Structure

```
P6/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                    # Original datasets
│   ├── processed/              # Preprocessed data
│   └── sample/                 # Sample datasets for testing
├── models/
│   ├── classical/              # Sklearn models
│   ├── deep_learning/          # LSTM, CNN models
│   └── transformers/           # BERT, RoBERTa
├── src/
│   ├── preprocessing/          # Text preprocessing pipeline
│   ├── features/               # Feature engineering
│   ├── models/                 # Model definitions
│   ├── explainability/         # SHAP, LIME
│   ├── training/               # Training scripts
│   ├── backend/                # FastAPI application
│   └── frontend/               # React application
├── notebooks/                  # Jupyter notebooks for analysis
├── tests/                      # Unit tests
└── docs/                       # Additional documentation
```

## 🔧 Configuration

Edit `src/config.py` to customize:
- Model parameters
- Preprocessing options
- API settings
- Database configuration

## 📖 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict` | Predict if news is real or fake |
| POST | `/api/predict/batch` | Batch prediction from CSV |
| GET | `/api/explain/{id}` | Get explanation for prediction |
| GET | `/api/history` | Get prediction history |
| GET | `/api/models` | List available models |
| GET | `/api/metrics/{model}` | Get model evaluation metrics |

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src
```

## 📝 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- Kaggle Fake News Dataset
- LIAR Dataset
- Hugging Face Transformers
- SHAP/LIME libraries
