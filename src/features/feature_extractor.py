"""
Feature Engineering Module for Fake News Detection.
Implements TF-IDF, Word Embeddings, BERT, and Stylometric features.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple, Union, Dict, Any
from dataclasses import dataclass
import logging
import json
from pathlib import Path
import pickle
import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FeatureConfig:
    """Configuration for feature extraction."""
    
    # TF-IDF parameters
    tfidf_max_features: int = 10000
    tfidf_ngram_range: Tuple[int, int] = (1, 3)
    tfidf_min_df: int = 2
    tfidf_max_df: float = 0.95
    
    # Word2Vec parameters
    word2vec_dim: int = 300
    word2vec_window: int = 5
    word2vec_min_count: int = 2
    
    # Stylometric features
    use_stylometric: bool = True


class TFIDFExtractor:
    """
    TF-IDF Feature Extractor.
    
    Extracts Term Frequency-Inverse Document Frequency features
    at both word and n-gram levels.
    """
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        """
        Initialize TF-IDF extractor.
        
        Args:
            config: Feature configuration
        """
        self.config = config or FeatureConfig()
        
        self.vectorizer = TfidfVectorizer(
            max_features=self.config.tfidf_max_features,
            ngram_range=self.config.tfidf_ngram_range,
            min_df=self.config.tfidf_min_df,
            max_df=self.config.tfidf_max_df,
            sublinear_tf=True,
            strip_accents='unicode',
            analyzer='word',
            token_pattern=r'\w{2,}',
            norm='l2'
        )
        
        self.is_fitted = False
        logger.info("TFIDFExtractor initialized")
    
    def fit(self, texts: List[str]) -> 'TFIDFExtractor':
        """
        Fit the TF-IDF vectorizer on texts.
        
        Args:
            texts: List of text documents
            
        Returns:
            Self for chaining
        """
        logger.info(f"Fitting TF-IDF on {len(texts)} documents...")
        self.vectorizer.fit(texts)
        self.is_fitted = True
        logger.info(f"TF-IDF fitted with vocabulary size: {len(self.vectorizer.vocabulary_)}")
        return self
    
    def transform(self, texts: List[str]) -> csr_matrix:
        """
        Transform texts to TF-IDF features.
        
        Args:
            texts: List of text documents
            
        Returns:
            Sparse matrix of TF-IDF features
        """
        if not self.is_fitted:
            raise ValueError("TF-IDF vectorizer not fitted. Call fit() first.")
        
        return self.vectorizer.transform(texts)
    
    def fit_transform(self, texts: List[str]) -> csr_matrix:
        """
        Fit and transform texts to TF-IDF features.
        
        Args:
            texts: List of text documents
            
        Returns:
            Sparse matrix of TF-IDF features
        """
        self.fit(texts)
        return self.transform(texts)
    
    def get_feature_names(self) -> List[str]:
        """Get feature names from vocabulary."""
        return self.vectorizer.get_feature_names_out().tolist()
    
    def save(self, path: Union[str, Path]) -> None:
        """Save vectorizer to disk."""
        joblib.dump(self.vectorizer, path)
        logger.info(f"TF-IDF vectorizer saved to {path}")
    
    def load(self, path: Union[str, Path]) -> None:
        """Load vectorizer from disk."""
        self.vectorizer = joblib.load(path)
        self.is_fitted = True
        logger.info(f"TF-IDF vectorizer loaded from {path}")


class Word2VecExtractor:
    """
    Word2Vec Embedding Extractor.
    
    Creates document embeddings using Word2Vec word vectors.
    """
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        """
        Initialize Word2Vec extractor.
        
        Args:
            config: Feature configuration
        """
        self.config = config or FeatureConfig()
        self.model = None
        self.is_fitted = False
        logger.info("Word2VecExtractor initialized")
    
    def fit(self, tokenized_texts: List[List[str]]) -> 'Word2VecExtractor':
        """
        Train Word2Vec model on tokenized texts.
        
        Args:
            tokenized_texts: List of tokenized documents
            
        Returns:
            Self for chaining
        """
        try:
            from gensim.models import Word2Vec
        except ImportError:
            logger.error("Gensim not installed. Install with: pip install gensim")
            raise
        
        logger.info(f"Training Word2Vec on {len(tokenized_texts)} documents...")
        
        self.model = Word2Vec(
            sentences=tokenized_texts,
            vector_size=self.config.word2vec_dim,
            window=self.config.word2vec_window,
            min_count=self.config.word2vec_min_count,
            workers=4,
            epochs=10
        )
        
        self.is_fitted = True
        logger.info(f"Word2Vec trained with vocabulary size: {len(self.model.wv)}")
        return self
    
    def _document_vector(self, tokens: List[str]) -> np.ndarray:
        """
        Compute document vector as average of word vectors.
        
        Args:
            tokens: List of tokens
            
        Returns:
            Document embedding vector
        """
        vectors = []
        for token in tokens:
            if token in self.model.wv:
                vectors.append(self.model.wv[token])
        
        if vectors:
            return np.mean(vectors, axis=0)
        else:
            return np.zeros(self.config.word2vec_dim)
    
    def transform(self, tokenized_texts: List[List[str]]) -> np.ndarray:
        """
        Transform tokenized texts to document embeddings.
        
        Args:
            tokenized_texts: List of tokenized documents
            
        Returns:
            Array of document embeddings
        """
        if not self.is_fitted:
            raise ValueError("Word2Vec model not fitted. Call fit() first.")
        
        embeddings = [self._document_vector(tokens) for tokens in tokenized_texts]
        return np.array(embeddings)
    
    def fit_transform(self, tokenized_texts: List[List[str]]) -> np.ndarray:
        """
        Fit and transform tokenized texts.
        
        Args:
            tokenized_texts: List of tokenized documents
            
        Returns:
            Array of document embeddings
        """
        self.fit(tokenized_texts)
        return self.transform(tokenized_texts)
    
    def save(self, path: Union[str, Path]) -> None:
        """Save model to disk."""
        if self.model:
            self.model.save(str(path))
            logger.info(f"Word2Vec model saved to {path}")
    
    def load(self, path: Union[str, Path]) -> None:
        """Load model from disk."""
        from gensim.models import Word2Vec
        self.model = Word2Vec.load(str(path))
        self.is_fitted = True
        logger.info(f"Word2Vec model loaded from {path}")


class StyleFeatureExtractor:
    """
    Stylometric Feature Extractor.
    
    Extracts linguistic style features that may indicate fake news:
    - Sentence statistics
    - Lexical diversity
    - Punctuation usage
    - Emotional/sensational word usage
    """
    
    # Sensational/emotional word lists
    EMOTIONAL_WORDS = {
        'shock', 'shocking', 'unbelievable', 'incredible', 'amazing', 'terrifying',
        'horrifying', 'outrageous', 'explosive', 'bombshell', 'breaking', 'urgent',
        'warning', 'alert', 'danger', 'deadly', 'horrific', 'devastating', 'tragic',
        'miracle', 'secret', 'exposed', 'revealed', 'hidden', 'banned', 'censored'
    }
    
    CLICKBAIT_WORDS = {
        'you', 'your', "won't", 'believe', 'never', 'ever', 'what', 'happens',
        'next', 'see', 'know', 'must', 'need', 'secret', 'trick', 'simple',
        'easy', 'weird', 'strange', 'crazy', 'insane', 'mind-blowing'
    }
    
    def __init__(self):
        """Initialize stylometric feature extractor."""
        logger.info("StyleFeatureExtractor initialized")
    
    def extract_features(self, text: str) -> Dict[str, float]:
        """
        Extract stylometric features from text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of feature names to values
        """
        features = {}
        
        if not text or not isinstance(text, str):
            return self._empty_features()
        
        # Basic text statistics
        words = text.split()
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Word count
        features['word_count'] = len(words)
        
        # Sentence count
        features['sentence_count'] = len(sentences) if sentences else 1
        
        # Average word length
        if words:
            features['avg_word_length'] = np.mean([len(w) for w in words])
        else:
            features['avg_word_length'] = 0
        
        # Average sentence length
        if sentences:
            features['avg_sentence_length'] = np.mean([len(s.split()) for s in sentences])
        else:
            features['avg_sentence_length'] = 0
        
        # Lexical diversity (Type-Token Ratio)
        if words:
            features['lexical_diversity'] = len(set(words)) / len(words)
        else:
            features['lexical_diversity'] = 0
        
        # Punctuation features
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['exclamation_ratio'] = features['exclamation_count'] / max(len(words), 1)
        features['question_ratio'] = features['question_count'] / max(len(words), 1)
        
        # Capital letter usage
        caps_count = sum(1 for c in text if c.isupper())
        features['caps_ratio'] = caps_count / max(len(text), 1)
        
        # All caps words
        all_caps_words = sum(1 for w in words if w.isupper() and len(w) > 1)
        features['all_caps_words_ratio'] = all_caps_words / max(len(words), 1)
        
        # Emotional/sensational words
        lower_words = set(w.lower() for w in words)
        emotional_count = len(lower_words.intersection(self.EMOTIONAL_WORDS))
        clickbait_count = len(lower_words.intersection(self.CLICKBAIT_WORDS))
        
        features['emotional_words_count'] = emotional_count
        features['emotional_words_ratio'] = emotional_count / max(len(words), 1)
        features['clickbait_words_count'] = clickbait_count
        features['clickbait_words_ratio'] = clickbait_count / max(len(words), 1)
        
        # Quote usage
        quote_count = text.count('"') + text.count("'")
        features['quote_count'] = quote_count
        
        # Number/digit ratio
        digit_count = sum(1 for c in text if c.isdigit())
        features['digit_ratio'] = digit_count / max(len(text), 1)
        
        # Unique words ratio
        if words:
            word_freq = Counter(words)
            hapax_legomena = sum(1 for w, c in word_freq.items() if c == 1)
            features['hapax_ratio'] = hapax_legomena / max(len(words), 1)
        else:
            features['hapax_ratio'] = 0
        
        return features
    
    def _empty_features(self) -> Dict[str, float]:
        """Return empty features dictionary."""
        feature_names = [
            'word_count', 'sentence_count', 'avg_word_length', 'avg_sentence_length',
            'lexical_diversity', 'exclamation_count', 'question_count',
            'exclamation_ratio', 'question_ratio', 'caps_ratio', 'all_caps_words_ratio',
            'emotional_words_count', 'emotional_words_ratio', 'clickbait_words_count',
            'clickbait_words_ratio', 'quote_count', 'digit_ratio', 'hapax_ratio'
        ]
        return {name: 0.0 for name in feature_names}
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Extract stylometric features from multiple texts.
        
        Args:
            texts: List of text documents
            
        Returns:
            Array of feature vectors
        """
        features_list = [self.extract_features(text) for text in texts]
        
        # Convert to DataFrame for consistent column ordering
        df = pd.DataFrame(features_list)
        
        return df.values
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names."""
        return list(self._empty_features().keys())


class BERTFeatureExtractor:
    """
    BERT Embedding Extractor.
    
    Uses pre-trained BERT to extract contextual embeddings.
    """
    
    def __init__(self, model_name: str = "bert-base-uncased", max_length: int = 512):
        """
        Initialize BERT extractor.
        
        Args:
            model_name: Name of the pre-trained BERT model
            max_length: Maximum sequence length
        """
        self.model_name = model_name
        self.max_length = max_length
        self.model = None
        self.tokenizer = None
        self.device = None
        self._initialized = False
        logger.info(f"BERTFeatureExtractor initialized with model: {model_name}")
    
    def _initialize(self):
        """Lazy initialization of BERT model."""
        if self._initialized:
            return
        
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError:
            logger.error("Transformers or torch not installed.")
            raise
        
        logger.info(f"Loading BERT model: {self.model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        
        self._initialized = True
        logger.info(f"BERT model loaded on device: {self.device}")
    
    def transform(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Extract BERT embeddings from texts.
        
        Args:
            texts: List of text documents
            batch_size: Batch size for processing
            
        Returns:
            Array of BERT embeddings
        """
        self._initialize()
        
        import torch
        
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            # Move to device
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            
            # Get embeddings
            with torch.no_grad():
                outputs = self.model(**encoded)
                
                # Use CLS token embedding
                cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.extend(cls_embeddings)
        
        return np.array(embeddings)


class FeatureEngineer:
    """
    Main Feature Engineering class.
    
    Combines multiple feature extraction methods.
    """
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        """
        Initialize feature engineer.
        
        Args:
            config: Feature configuration
        """
        self.config = config or FeatureConfig()
        
        # Initialize extractors
        self.tfidf_extractor = TFIDFExtractor(config)
        self.style_extractor = StyleFeatureExtractor()
        self.word2vec_extractor = None
        self.bert_extractor = None
        
        self.is_fitted = False
        logger.info("FeatureEngineer initialized")
    
    def fit(self, texts: List[str], tokenized_texts: Optional[List[List[str]]] = None):
        """
        Fit feature extractors on training data.
        
        Args:
            texts: List of text documents
            tokenized_texts: List of tokenized documents (for Word2Vec)
        """
        # Fit TF-IDF
        self.tfidf_extractor.fit(texts)
        
        # Fit Word2Vec if tokenized texts provided
        if tokenized_texts:
            self.word2vec_extractor = Word2VecExtractor(self.config)
            self.word2vec_extractor.fit(tokenized_texts)
        
        self.is_fitted = True
        logger.info("FeatureEngineer fitted successfully")
    
    def transform(
        self,
        texts: List[str],
        feature_type: str = 'tfidf',
        tokenized_texts: Optional[List[List[str]]] = None
    ) -> Union[np.ndarray, csr_matrix]:
        """
        Transform texts to features.
        
        Args:
            texts: List of text documents
            feature_type: Type of features ('tfidf', 'word2vec', 'bert', 'combined')
            tokenized_texts: Tokenized texts for Word2Vec
            
        Returns:
            Feature matrix
        """
        if feature_type == 'tfidf':
            return self.tfidf_extractor.transform(texts)
        
        elif feature_type == 'word2vec':
            if self.word2vec_extractor is None:
                raise ValueError("Word2Vec not fitted. Provide tokenized_texts during fit().")
            if tokenized_texts is None:
                raise ValueError("tokenized_texts required for Word2Vec transform.")
            return self.word2vec_extractor.transform(tokenized_texts)
        
        elif feature_type == 'bert':
            if self.bert_extractor is None:
                self.bert_extractor = BERTFeatureExtractor()
            return self.bert_extractor.transform(texts)
        
        elif feature_type == 'stylometric':
            return self.style_extractor.transform(texts)
        
        elif feature_type == 'combined':
            # Combine TF-IDF with stylometric features
            tfidf_features = self.tfidf_extractor.transform(texts)
            style_features = self.style_extractor.transform(texts)
            return hstack([tfidf_features, csr_matrix(style_features)])
        
        else:
            raise ValueError(f"Unknown feature type: {feature_type}")
    
    def get_tfidf_feature_names(self) -> List[str]:
        """Get TF-IDF feature names."""
        return self.tfidf_extractor.get_feature_names()
    
    def get_style_feature_names(self) -> List[str]:
        """Get stylometric feature names."""
        return self.style_extractor.get_feature_names()
    
    def save(self, directory: Union[str, Path]) -> None:
        """Save all extractors to directory."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        
        self.tfidf_extractor.save(directory / 'tfidf_vectorizer.joblib')
        
        if self.word2vec_extractor:
            self.word2vec_extractor.save(directory / 'word2vec.model')
        
        logger.info(f"FeatureEngineer saved to {directory}")
    
    def load(self, directory: Union[str, Path]) -> None:
        """Load all extractors from directory."""
        directory = Path(directory)
        
        self.tfidf_extractor.load(directory / 'tfidf_vectorizer.joblib')
        
        word2vec_path = directory / 'word2vec.model'
        if word2vec_path.exists():
            self.word2vec_extractor = Word2VecExtractor(self.config)
            self.word2vec_extractor.load(word2vec_path)
        
        self.is_fitted = True
        logger.info(f"FeatureEngineer loaded from {directory}")


if __name__ == "__main__":
    # Example usage
    sample_texts = [
        "BREAKING NEWS! Scientists discover amazing cure for disease!!!",
        "A new study published in Nature shows promising results for treatment.",
        "You WON'T BELIEVE what happens next! Secret revealed!!!",
        "The president announced new policy changes during today's press conference."
    ]
    
    # TF-IDF features
    print("=" * 60)
    print("TF-IDF Features")
    print("=" * 60)
    
    tfidf = TFIDFExtractor()
    tfidf_features = tfidf.fit_transform(sample_texts)
    print(f"TF-IDF shape: {tfidf_features.shape}")
    print(f"Feature names (first 10): {tfidf.get_feature_names()[:10]}")
    
    # Stylometric features
    print("\n" + "=" * 60)
    print("Stylometric Features")
    print("=" * 60)
    
    style = StyleFeatureExtractor()
    for i, text in enumerate(sample_texts):
        features = style.extract_features(text)
        print(f"\nText {i + 1}:")
        print(f"  Emotional ratio: {features['emotional_words_ratio']:.4f}")
        print(f"  Clickbait ratio: {features['clickbait_words_ratio']:.4f}")
        print(f"  Exclamation ratio: {features['exclamation_ratio']:.4f}")
        print(f"  Caps ratio: {features['caps_ratio']:.4f}")
