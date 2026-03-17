"""
Complete Production Pipeline for Fake News Detection.

Wires together:
    Preprocessing → Feature Extraction → Feature Selection → 
    ML Model Training → Cross-Validation → LLM Integration → 
    Inference with confidence routing.

This is the single entry point for both training and inference.
"""

import sys
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
from datetime import datetime
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix, issparse
import joblib

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import TextPreprocessor
from src.features.feature_extractor import TFIDFExtractor, StyleFeatureExtractor
from src.features.advanced_features import (
    ReadabilityExtractor, URLFeatureExtractor,
    POSTagExtractor, MisspellingDetector, ComprehensiveFeatureExtractor
)
from src.feature_selection.selector import (
    InformationGainSelector, SequentialForwardSelector, FeatureSelectionPipeline
)
from src.models.adaboost_model import AdaBoostModel
from src.evaluation.evaluator import ModelEvaluator, CrossValidator, ModelComparator
from src.llm_integration.llm_handler import LLMHandler, HybridClassifier, LLMConfig

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""
    
    # Data
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42
    
    # Features
    tfidf_max_features: int = 10000
    tfidf_ngram_range: Tuple[int, int] = (1, 3)
    use_readability: bool = True
    use_url_features: bool = True
    use_pos_features: bool = True
    use_misspelling: bool = True
    use_stylometric: bool = True
    
    # Feature selection
    ig_top_k: int = 500
    sfs_n_features: int = 100
    skip_sfs: bool = True  # SFS is slow; default to IG only
    
    # Feature scaling
    scale_supplementary: bool = True
    
    # Model
    adaboost_n_estimators: int = 200
    adaboost_learning_rate: float = 0.1
    adaboost_base_depth: int = 2
    tune_hyperparams: bool = False
    
    # Cross-validation
    cv_folds: int = 5
    
    # LLM
    llm_api_key: Optional[str] = None
    llm_model: str = "gpt-4o-mini"
    confidence_threshold_high: float = 0.85
    confidence_threshold_low: float = 0.55
    
    # Paths
    output_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "models")
    
    def to_dict(self) -> Dict[str, Any]:
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, Path):
                d[k] = str(v)
            elif isinstance(v, tuple):
                d[k] = list(v)
            else:
                d[k] = v
        return d


class TrainingPipeline:
    """
    Full training pipeline.
    
    Steps:
    1. Load & validate data
    2. Preprocess text
    3. Extract TF-IDF features
    4. Extract supplementary features (readability, URL, POS, misspelling, stylometric)
    5. Combine feature matrices
    6. Feature selection (Information Gain → optional SFS)
    7. Train AdaBoost (primary) + comparison models
    8. Cross-validate
    9. Evaluate on holdout test set
    10. Save models and artifacts
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        
        # Initialize components
        self.preprocessor = TextPreprocessor()
        self.tfidf = TFIDFExtractor()
        self.style_extractor = StyleFeatureExtractor()
        self.comprehensive_extractor = ComprehensiveFeatureExtractor()
        self.scaler = StandardScaler()
        self.ig_selector = InformationGainSelector(n_features=self.config.ig_top_k)
        self.feature_selection = FeatureSelectionPipeline(
            ig_top_k=self.config.ig_top_k,
            sfs_n_features=self.config.sfs_n_features,
            skip_sfs=self.config.skip_sfs
        )
        
        # Models
        self.primary_model = AdaBoostModel(
            n_estimators=self.config.adaboost_n_estimators,
            learning_rate=self.config.adaboost_learning_rate,
            base_max_depth=self.config.adaboost_base_depth
        )
        
        # Results
        self.artifacts: Dict[str, Any] = {}
        self.metrics: Dict[str, Any] = {}
        
        logger.info("TrainingPipeline initialized")
    
    def load_data(self, data_path: Optional[str] = None) -> pd.DataFrame:
        """Load dataset from CSV or use sample."""
        if data_path:
            path = Path(data_path)
            if path.exists():
                df = pd.read_csv(path)
                logger.info(f"Loaded dataset: {len(df)} rows from {path}")
                return df
        
        # Try Kaggle format
        raw_dir = PROJECT_ROOT / "data" / "raw"
        true_path = raw_dir / "True.csv"
        fake_path = raw_dir / "Fake.csv"
        
        if true_path.exists() and fake_path.exists():
            true_df = pd.read_csv(true_path)
            true_df['label'] = 0
            fake_df = pd.read_csv(fake_path)
            fake_df['label'] = 1
            df = pd.concat([true_df, fake_df], ignore_index=True)
            df['text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
            df = df.sample(frac=1, random_state=self.config.random_state).reset_index(drop=True)
            logger.info(f"Loaded Kaggle dataset: {len(df)} rows")
            return df
        
        # Use sample
        sample_path = PROJECT_ROOT / "data" / "sample" / "sample_news.csv"
        if sample_path.exists():
            df = pd.read_csv(sample_path)
            logger.info(f"Using sample dataset: {len(df)} rows")
            return df
        
        raise FileNotFoundError("No dataset found.")
    
    def validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean the dataset."""
        required_cols = ['text', 'label']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Remove nulls
        initial = len(df)
        df = df.dropna(subset=['text', 'label'])
        df = df[df['text'].str.len() > 10]
        df['label'] = df['label'].astype(int)
        
        # Validate labels are binary
        unique_labels = df['label'].unique()
        if not set(unique_labels).issubset({0, 1}):
            raise ValueError(f"Labels must be 0/1, found: {unique_labels}")
        
        dropped = initial - len(df)
        if dropped > 0:
            logger.warning(f"Dropped {dropped} invalid rows")
        
        logger.info(f"Data validated: {len(df)} samples, distribution: {df['label'].value_counts().to_dict()}")
        return df
    
    def run(self, data_path: Optional[str] = None) -> Dict[str, Any]:
        """Execute the full training pipeline."""
        start_time = time.time()
        
        logger.info("=" * 70)
        logger.info("FAKE NEWS DETECTION - TRAINING PIPELINE")
        logger.info("=" * 70)
        
        # 1. Load & validate
        df = self.load_data(data_path)
        df = self.validate_data(df)
        
        # 2. Split data
        texts = df['text'].tolist()
        labels = df['label'].values
        
        X_train_idx, X_test_idx, y_train, y_test = train_test_split(
            range(len(texts)), labels,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=labels
        )
        
        train_texts = [texts[i] for i in X_train_idx]
        test_texts = [texts[i] for i in X_test_idx]
        
        logger.info(f"Train: {len(train_texts)}, Test: {len(test_texts)}")
        
        # 3. Preprocess
        logger.info("\nStep 1: Preprocessing...")
        train_processed = [self.preprocessor.preprocess(t) for t in train_texts]
        test_processed = [self.preprocessor.preprocess(t) for t in test_texts]
        
        # 4. TF-IDF features
        logger.info("\nStep 2: Extracting TF-IDF features...")
        self.tfidf.vectorizer.max_features = self.config.tfidf_max_features
        self.tfidf.vectorizer.ngram_range = self.config.tfidf_ngram_range
        X_train_tfidf = self.tfidf.fit_transform(train_processed)
        X_test_tfidf = self.tfidf.transform(test_processed)
        tfidf_names = self.tfidf.get_feature_names()
        logger.info(f"  TF-IDF shape: {X_train_tfidf.shape}")
        
        # 5. Supplementary features
        logger.info("\nStep 3: Extracting supplementary features...")
        X_train_supp = self.comprehensive_extractor.transform(train_texts)
        X_test_supp = self.comprehensive_extractor.transform(test_texts)
        supp_names = self.comprehensive_extractor.get_feature_names()
        
        # Also extract stylometric
        X_train_style = self.style_extractor.transform(train_texts)
        X_test_style = self.style_extractor.transform(test_texts)
        style_names = self.style_extractor.get_feature_names()
        
        logger.info(f"  Supplementary: {X_train_supp.shape[1]} features")
        logger.info(f"  Stylometric: {X_train_style.shape[1]} features")
        
        # 6. Scale supplementary features
        if self.config.scale_supplementary:
            X_train_combined_supp = np.hstack([X_train_supp, X_train_style])
            X_test_combined_supp = np.hstack([X_test_supp, X_test_style])
            X_train_combined_supp = self.scaler.fit_transform(X_train_combined_supp)
            X_test_combined_supp = self.scaler.transform(X_test_combined_supp)
        else:
            X_train_combined_supp = np.hstack([X_train_supp, X_train_style])
            X_test_combined_supp = np.hstack([X_test_supp, X_test_style])
        
        # 7. Combine TF-IDF + supplementary
        X_train_full = hstack([X_train_tfidf, csr_matrix(X_train_combined_supp)])
        X_test_full = hstack([X_test_tfidf, csr_matrix(X_test_combined_supp)])
        all_feature_names = tfidf_names + supp_names + style_names
        
        logger.info(f"\n  Combined feature matrix: {X_train_full.shape}")
        
        # 8. Feature selection
        logger.info("\nStep 4: Feature Selection (Information Gain)...")
        X_train_selected = self.ig_selector.fit_transform(
            X_train_full, y_train, all_feature_names
        )
        X_test_selected = self.ig_selector.transform(X_test_full)
        
        selected_names = [all_feature_names[i] for i in self.ig_selector.selected_indices_]
        logger.info(f"  Selected {X_train_selected.shape[1]} features")
        
        # Convert sparse to dense for AdaBoost
        if issparse(X_train_selected):
            X_train_selected = X_train_selected.toarray()
            X_test_selected = X_test_selected.toarray()
        
        # 9. Train primary model (AdaBoost)
        logger.info("\nStep 5: Training AdaBoost (primary model)...")
        
        if self.config.tune_hyperparams:
            logger.info("  Running hyperparameter tuning...")
            tuning_result = self.primary_model.hyperparameter_tuning(
                X_train_selected, y_train, cv=self.config.cv_folds
            )
            self.metrics['tuning'] = tuning_result
        else:
            self.primary_model.fit(X_train_selected, y_train)
        
        # 10. Evaluate
        logger.info("\nStep 6: Evaluation...")
        
        # Holdout evaluation
        y_pred = self.primary_model.predict(X_test_selected)
        y_proba = self.primary_model.predict_proba(X_test_selected)
        
        eval_result = ModelEvaluator.evaluate(
            y_test, y_pred, y_proba[:, 1], "AdaBoost"
        )
        logger.info(f"\n{eval_result.summary()}")
        
        # Cross-validation
        logger.info("\nStep 7: Cross-Validation...")
        cv = CrossValidator(n_folds=self.config.cv_folds)
        cv_result = cv.cross_validate(
            self.primary_model._raw_model,
            X_train_selected, y_train,
            "AdaBoost"
        )
        logger.info(f"\n{cv_result.summary()}")
        
        # Feature importance
        top_features = self.primary_model.get_feature_importance(selected_names, top_n=20)
        logger.info("\nTop 20 Features:")
        for name, importance in top_features:
            logger.info(f"  {name}: {importance:.6f}")
        
        # 11. Save everything
        logger.info("\nStep 8: Saving artifacts...")
        self._save_artifacts(selected_names, eval_result, cv_result, top_features)
        
        total_time = time.time() - start_time
        logger.info(f"\nPipeline complete in {total_time:.1f}s")
        
        return {
            'holdout_metrics': eval_result.to_dict(),
            'cv_metrics': cv_result.to_dict(),
            'n_features': X_train_selected.shape[1],
            'n_samples': len(train_texts),
            'top_features': top_features[:10],
            'training_time_sec': total_time
        }
    
    def _save_artifacts(self, feature_names, eval_result, cv_result, top_features):
        """Save all model artifacts."""
        output = self.config.output_dir
        output.mkdir(parents=True, exist_ok=True)
        
        # Save primary model
        self.primary_model.save(output / "classical" / "adaboost.joblib")
        
        # Save TF-IDF vectorizer
        self.tfidf.save(output / "features" / "tfidf_vectorizer.joblib")
        
        # Save scaler
        joblib.dump(self.scaler, output / "features" / "supplementary_scaler.joblib")
        
        # Save feature selector
        joblib.dump({
            'ig_scores': self.ig_selector.mi_scores_,
            'selected_indices': self.ig_selector.selected_indices_,
            'feature_names': feature_names
        }, output / "features" / "feature_selector.joblib")
        
        # Save pipeline config
        config_path = output / "pipeline_config.json"
        with open(config_path, 'w') as f:
            json.dump(self.config.to_dict(), f, indent=2, default=str)
        
        # Save evaluation results
        results_path = output / "training_results.json"
        with open(results_path, 'w') as f:
            json.dump({
                'holdout': eval_result.to_dict(),
                'cross_validation': cv_result.to_dict(),
                'top_features': [(n, float(s)) for n, s in top_features],
                'timestamp': datetime.now().isoformat()
            }, f, indent=2)
        
        logger.info(f"All artifacts saved to {output}")


class InferencePipeline:
    """
    Production inference pipeline.
    
    Steps:
    1. Validate input text
    2. Preprocess
    3. Extract TF-IDF features
    4. Extract supplementary features
    5. Combine & select features
    6. AdaBoost prediction → confidence
    7. Confidence routing:
       - High → return ML prediction
       - Medium/Low or political → invoke LLM
    8. Return: (label, confidence, explanation, evidence)
    """
    
    def __init__(
        self,
        models_dir: Optional[Path] = None,
        llm_api_key: Optional[str] = None
    ):
        self.models_dir = models_dir or PROJECT_ROOT / "models"
        self._loaded = False
        
        # Components (loaded lazily)
        self.preprocessor = TextPreprocessor()
        self.tfidf = TFIDFExtractor()
        self.style_extractor = StyleFeatureExtractor()
        self.comprehensive_extractor = ComprehensiveFeatureExtractor()
        self.scaler = None
        self.feature_selector = None
        self.model = AdaBoostModel()
        
        # LLM
        self.hybrid_classifier = None
        if llm_api_key:
            config = LLMConfig(api_key=llm_api_key)
            self.hybrid_classifier = HybridClassifier(config=config)
        else:
            # Mock mode
            self.hybrid_classifier = HybridClassifier(config=LLMConfig(mock_mode=True))
    
    def load(self):
        """Load all saved artifacts."""
        if self._loaded:
            return
        
        logger.info("Loading inference pipeline artifacts...")
        
        # Load TF-IDF
        tfidf_path = self.models_dir / "features" / "tfidf_vectorizer.joblib"
        if tfidf_path.exists():
            self.tfidf.load(tfidf_path)
        
        # Load scaler
        scaler_path = self.models_dir / "features" / "supplementary_scaler.joblib"
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
        
        # Load feature selector
        selector_path = self.models_dir / "features" / "feature_selector.joblib"
        if selector_path.exists():
            data = joblib.load(selector_path)
            self.feature_selector = data
        
        # Load model
        model_path = self.models_dir / "classical" / "adaboost.joblib"
        if model_path.exists():
            self.model.load(model_path)
        
        self._loaded = True
        logger.info("Inference pipeline loaded successfully")
    
    def predict(self, text: str, use_llm: bool = True) -> Dict[str, Any]:
        """
        Full inference on a single text.
        
        Args:
            text: Raw news article text.
            use_llm: Whether to use LLM for low-confidence / political content.
            
        Returns:
            Complete prediction result with label, confidence, explanation.
        """
        self.load()
        
        # 1. Validate
        if not text or len(text.strip()) < 10:
            return {
                'error': 'Text too short for analysis (minimum 10 characters)',
                'final_label': 'UNKNOWN',
                'final_confidence': 0.0
            }
        
        # 2. Preprocess
        processed = self.preprocessor.preprocess(text)
        
        # 3. Extract features
        X_tfidf = self.tfidf.transform([processed])
        X_supp = self.comprehensive_extractor.transform([text])
        X_style = self.style_extractor.transform([text])
        
        # 4. Scale supplementary
        X_combined_supp = np.hstack([X_supp, X_style])
        if self.scaler is not None:
            X_combined_supp = self.scaler.transform(X_combined_supp)
        
        # 5. Combine
        X_full = hstack([X_tfidf, csr_matrix(X_combined_supp)])
        
        # 6. Select features
        if self.feature_selector is not None:
            indices = self.feature_selector['selected_indices']
            X_selected = X_full[:, indices]
        else:
            X_selected = X_full
        
        if issparse(X_selected):
            X_selected = X_selected.toarray()
        
        # 7. ML prediction
        prediction = self.model.predict(X_selected)[0]
        probabilities = self.model.predict_proba(X_selected)[0]
        ml_confidence = float(probabilities[prediction])
        ml_label = "FAKE" if prediction == 1 else "REAL"
        
        # Get top features for explanation
        top_features = []
        if self.model.feature_importances_ is not None and self.feature_selector is not None:
            feature_names = self.feature_selector.get('feature_names', [])
            importances = self.model.feature_importances_
            if len(feature_names) == len(importances):
                sorted_idx = np.argsort(importances)[::-1][:10]
                top_features = [feature_names[i] for i in sorted_idx]
        
        ml_prediction = {
            'prediction': int(prediction),
            'prediction_label': ml_label,
            'confidence': ml_confidence,
            'probabilities': {
                'real': float(probabilities[0]),
                'fake': float(probabilities[1])
            },
            'top_features': top_features
        }
        
        # 8. Hybrid classification (ML + LLM)
        if use_llm and self.hybrid_classifier:
            hybrid_result = self.hybrid_classifier.classify(text, ml_prediction)
            return {
                'final_label': hybrid_result['final_label'],
                'final_confidence': hybrid_result['final_confidence'],
                'ml_label': ml_label,
                'ml_confidence': ml_confidence,
                'is_political': hybrid_result['is_political'],
                'llm_invoked': hybrid_result['llm_invoked'],
                'explanation': hybrid_result['explanation'],
                'evidence_requested': hybrid_result['evidence_requested'],
                'top_features': top_features,
                'probabilities': ml_prediction['probabilities']
            }
        
        return {
            'final_label': ml_label,
            'final_confidence': ml_confidence,
            'ml_label': ml_label,
            'ml_confidence': ml_confidence,
            'is_political': False,
            'llm_invoked': False,
            'explanation': f"ML model classified as {ml_label} with {ml_confidence:.1%} confidence.",
            'evidence_requested': [],
            'top_features': top_features,
            'probabilities': ml_prediction['probabilities']
        }
    
    def predict_batch(
        self, texts: List[str], use_llm: bool = False
    ) -> List[Dict[str, Any]]:
        """Batch prediction."""
        return [self.predict(t, use_llm=use_llm) for t in texts]


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fake News Detection Pipeline")
    parser.add_argument('--mode', choices=['train', 'predict'], default='train')
    parser.add_argument('--data', type=str, help='Path to training CSV')
    parser.add_argument('--text', type=str, help='Text to predict (for predict mode)')
    parser.add_argument('--tune', action='store_true', help='Run hyperparameter tuning')
    parser.add_argument('--llm-key', type=str, help='OpenAI API key')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        config = PipelineConfig(tune_hyperparams=args.tune)
        pipeline = TrainingPipeline(config)
        results = pipeline.run(args.data)
        print(json.dumps(results, indent=2, default=str))
    
    elif args.mode == 'predict':
        if not args.text:
            print("ERROR: --text required for predict mode")
            sys.exit(1)
        
        pipeline = InferencePipeline(llm_api_key=args.llm_key)
        result = pipeline.predict(args.text)
        print(json.dumps(result, indent=2))
