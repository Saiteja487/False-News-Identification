"""
Configuration settings for the Fake News Detection System.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for dir_path in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


@dataclass
class PreprocessingConfig:
    """Configuration for text preprocessing pipeline."""
    
    lowercase: bool = True
    remove_html: bool = True
    remove_urls: bool = True
    remove_emails: bool = True
    remove_punctuation: bool = True
    remove_numbers: bool = False
    remove_emojis: bool = True
    expand_contractions: bool = True
    remove_stopwords: bool = True
    lemmatize: bool = True
    min_word_length: int = 2
    max_word_length: int = 50
    

@dataclass
class FeatureConfig:
    """Configuration for feature engineering."""
    
    # TF-IDF settings
    tfidf_max_features: int = 10000
    tfidf_ngram_range: tuple = (1, 3)
    tfidf_min_df: int = 2
    tfidf_max_df: float = 0.95
    
    # Word2Vec settings
    word2vec_dim: int = 300
    word2vec_window: int = 5
    word2vec_min_count: int = 2
    word2vec_epochs: int = 10
    
    # BERT settings
    bert_model_name: str = "bert-base-uncased"
    bert_max_length: int = 512
    
    # Stylometric features
    use_stylometric: bool = True


@dataclass
class ModelConfig:
    """Configuration for model training."""
    
    # Random seed
    random_state: int = 42
    
    # Train/test split
    test_size: float = 0.2
    validation_size: float = 0.1
    
    # Cross-validation
    cv_folds: int = 5
    
    # Class imbalance handling
    use_smote: bool = True
    class_weight: str = "balanced"
    
    # Classical models
    logistic_regression: Dict[str, Any] = field(default_factory=lambda: {
        "C": 1.0,
        "max_iter": 1000,
        "solver": "lbfgs"
    })
    
    naive_bayes: Dict[str, Any] = field(default_factory=lambda: {
        "alpha": 1.0
    })
    
    random_forest: Dict[str, Any] = field(default_factory=lambda: {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1
    })
    
    # Deep learning
    lstm: Dict[str, Any] = field(default_factory=lambda: {
        "embedding_dim": 300,
        "hidden_dim": 256,
        "num_layers": 2,
        "dropout": 0.3,
        "bidirectional": True
    })
    
    cnn: Dict[str, Any] = field(default_factory=lambda: {
        "embedding_dim": 300,
        "num_filters": 256,
        "filter_sizes": [3, 4, 5],
        "dropout": 0.5
    })
    
    # Transformer
    bert: Dict[str, Any] = field(default_factory=lambda: {
        "learning_rate": 2e-5,
        "epochs": 3,
        "batch_size": 16,
        "warmup_steps": 500,
        "max_length": 512
    })


@dataclass
class TrainingConfig:
    """Configuration for training process."""
    
    batch_size: int = 32
    epochs: int = 10
    learning_rate: float = 0.001
    early_stopping_patience: int = 3
    reduce_lr_patience: int = 2
    reduce_lr_factor: float = 0.5
    min_lr: float = 1e-7
    
    # Optimizer
    optimizer: str = "adam"
    weight_decay: float = 0.01
    
    # Gradient clipping
    max_grad_norm: float = 1.0


@dataclass
class APIConfig:
    """Configuration for API settings."""
    
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = True
    
    # CORS
    allow_origins: List[str] = field(default_factory=lambda: ["*"])
    allow_methods: List[str] = field(default_factory=lambda: ["*"])
    allow_headers: List[str] = field(default_factory=lambda: ["*"])
    
    # Rate limiting
    rate_limit: int = 100  # requests per minute
    
    # File upload
    max_upload_size: int = 10 * 1024 * 1024  # 10MB


@dataclass
class DatabaseConfig:
    """Configuration for database."""
    
    db_type: str = "sqlite"
    db_name: str = "fake_news_detector.db"
    db_path: Path = field(default_factory=lambda: BASE_DIR / "data" / "fake_news_detector.db")
    
    # Connection pool
    pool_size: int = 5
    max_overflow: int = 10


@dataclass
class ExplainabilityConfig:
    """Configuration for model explainability."""
    
    # SHAP settings
    shap_max_samples: int = 100
    shap_feature_names: int = 20
    
    # LIME settings
    lime_num_features: int = 20
    lime_num_samples: int = 5000
    
    # Highlight settings
    highlight_top_n: int = 10


# Global configuration instances
preprocessing_config = PreprocessingConfig()
feature_config = FeatureConfig()
model_config = ModelConfig()
training_config = TrainingConfig()
api_config = APIConfig()
database_config = DatabaseConfig()
explainability_config = ExplainabilityConfig()


# Model file paths
MODEL_PATHS = {
    "logistic_regression": MODELS_DIR / "classical" / "logistic_regression.joblib",
    "naive_bayes": MODELS_DIR / "classical" / "naive_bayes.joblib",
    "random_forest": MODELS_DIR / "classical" / "random_forest.joblib",
    "lstm": MODELS_DIR / "deep_learning" / "lstm.pt",
    "bilstm": MODELS_DIR / "deep_learning" / "bilstm.pt",
    "cnn": MODELS_DIR / "deep_learning" / "cnn.pt",
    "bert": MODELS_DIR / "transformers" / "bert",
}

# Feature paths
FEATURE_PATHS = {
    "tfidf_vectorizer": MODELS_DIR / "features" / "tfidf_vectorizer.joblib",
    "word2vec": MODELS_DIR / "features" / "word2vec.model",
    "label_encoder": MODELS_DIR / "features" / "label_encoder.joblib",
    "vocabulary": MODELS_DIR / "features" / "vocabulary.json",
}

# Create subdirectories
for path in list(MODEL_PATHS.values()) + list(FEATURE_PATHS.values()):
    path.parent.mkdir(parents=True, exist_ok=True)
