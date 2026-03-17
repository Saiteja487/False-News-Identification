"""
Complete Training Pipeline for Fake News Detection Models.
Trains Classical ML, Deep Learning, and Transformer models.
"""

import os
import sys
from pathlib import Path
import argparse
import json
import logging
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
import joblib

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import TextPreprocessor, PreprocessorConfig
from src.features import TFIDFExtractor, Word2VecExtractor, StyleFeatureExtractor, FeatureConfig
from src.models import (
    LogisticRegressionModel, NaiveBayesModel, RandomForestModel,
    DeepLearningModel, create_model, AdaBoostModel
)
from src.database import get_database

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataLoader:
    """Load and prepare datasets for training."""
    
    def __init__(self, data_dir: Optional[Path] = None):
        """
        Initialize data loader.
        
        Args:
            data_dir: Directory containing datasets
        """
        self.data_dir = data_dir or PROJECT_ROOT / "data"
    
    def load_kaggle_fake_news(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load Kaggle Fake News dataset.
        
        Expected files:
        - True.csv: Real news articles
        - Fake.csv: Fake news articles
        
        Returns:
            Tuple of (train_df, test_df)
        """
        true_path = self.data_dir / "raw" / "True.csv"
        fake_path = self.data_dir / "raw" / "Fake.csv"
        
        if true_path.exists() and fake_path.exists():
            logger.info("Loading Kaggle Fake News dataset...")
            
            true_df = pd.read_csv(true_path)
            true_df['label'] = 0  # Real
            
            fake_df = pd.read_csv(fake_path)
            fake_df['label'] = 1  # Fake
            
            # Combine
            df = pd.concat([true_df, fake_df], ignore_index=True)
            
            # Combine title and text
            df['text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
            
            # Shuffle
            df = df.sample(frac=1, random_state=42).reset_index(drop=True)
            
            logger.info(f"Loaded {len(df)} articles (Real: {len(true_df)}, Fake: {len(fake_df)})")
            
            return df
        
        return None
    
    def load_csv(self, filepath: Path, text_col: str = 'text', label_col: str = 'label') -> pd.DataFrame:
        """
        Load dataset from CSV file.
        
        Args:
            filepath: Path to CSV file
            text_col: Name of text column
            label_col: Name of label column
            
        Returns:
            DataFrame with 'text' and 'label' columns
        """
        df = pd.read_csv(filepath)
        
        if text_col not in df.columns:
            raise ValueError(f"Column '{text_col}' not found in {filepath}")
        if label_col not in df.columns:
            raise ValueError(f"Column '{label_col}' not found in {filepath}")
        
        return df[[text_col, label_col]].rename(columns={text_col: 'text', label_col: 'label'})
    
    def create_sample_dataset(self, n_samples: int = 1000) -> pd.DataFrame:
        """
        Create a sample dataset for testing.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            DataFrame with sample data
        """
        logger.info(f"Creating sample dataset with {n_samples} samples...")
        
        # Sample fake news patterns
        fake_templates = [
            "BREAKING: {topic} EXPOSED!!! {claim} Share before they delete this!!!",
            "SHOCKING: You won't believe what {person} did!!! {claim}",
            "URGENT WARNING: {topic} - {claim}!!! The truth they don't want you to know!!!",
            "EXPOSED: Secret {topic} revealed!!! {claim}",
            "{person} caught in MASSIVE scandal!!! {claim} SHARE NOW!!!",
        ]
        
        # Sample real news patterns
        real_templates = [
            "A new study published in {journal} suggests that {claim}.",
            "According to officials, {topic} has been addressed in the latest report.",
            "Researchers at {institution} have found that {claim}.",
            "The {organization} announced today that {claim}.",
            "In a press conference, {person} stated that {topic} remains a priority.",
        ]
        
        # Fill-in values
        topics = ['climate change', 'vaccine research', 'economic policy', 'technology', 'healthcare']
        claims = [
            'results show significant improvements',
            'the data indicates positive trends',
            'experts recommend further investigation',
            'findings support previous research',
            'analysis reveals new insights'
        ]
        persons = ['the president', 'scientists', 'researchers', 'officials', 'experts']
        journals = ['Nature', 'Science', 'JAMA', 'The Lancet', 'BMJ']
        institutions = ['Harvard', 'MIT', 'Stanford', 'Oxford', 'Cambridge']
        organizations = ['WHO', 'CDC', 'FDA', 'NIH', 'UN']
        
        import random
        
        data = []
        for i in range(n_samples):
            if i % 2 == 0:  # Fake
                template = random.choice(fake_templates)
                text = template.format(
                    topic=random.choice(topics),
                    claim=random.choice(claims),
                    person=random.choice(persons)
                )
                label = 1
            else:  # Real
                template = random.choice(real_templates)
                text = template.format(
                    topic=random.choice(topics),
                    claim=random.choice(claims),
                    person=random.choice(persons),
                    journal=random.choice(journals),
                    institution=random.choice(institutions),
                    organization=random.choice(organizations)
                )
                label = 0
            
            data.append({'text': text, 'label': label})
        
        df = pd.DataFrame(data)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        return df


class ModelTrainer:
    """
    Comprehensive model trainer for fake news detection.
    
    Handles:
    - Data preprocessing
    - Feature extraction
    - Model training
    - Evaluation
    - Model saving
    """
    
    def __init__(
        self,
        output_dir: Optional[Path] = None,
        random_state: int = 42
    ):
        """
        Initialize trainer.
        
        Args:
            output_dir: Directory to save models
            random_state: Random seed
        """
        self.output_dir = output_dir or PROJECT_ROOT / "models"
        self.random_state = random_state
        
        # Create directories
        (self.output_dir / "classical").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "deep_learning").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "transformers").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "features").mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.preprocessor = TextPreprocessor()
        self.tfidf_extractor = TFIDFExtractor()
        self.style_extractor = StyleFeatureExtractor()
        
        # Results storage
        self.results = {}
        
        logger.info(f"ModelTrainer initialized. Output dir: {self.output_dir}")
    
    def prepare_data(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        val_size: float = 0.1
    ) -> Dict[str, Any]:
        """
        Prepare data for training.
        
        Args:
            df: DataFrame with 'text' and 'label' columns
            test_size: Test set proportion
            val_size: Validation set proportion
            
        Returns:
            Dictionary with train/val/test data
        """
        logger.info("Preparing data...")
        
        texts = df['text'].tolist()
        labels = df['label'].tolist()
        
        # Preprocess texts
        logger.info("Preprocessing texts...")
        processed_texts = [self.preprocessor.preprocess(t) for t in texts]
        tokenized_texts = [self.preprocessor.preprocess(t, return_tokens=True) for t in texts]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            list(range(len(texts))),
            labels,
            test_size=test_size,
            random_state=self.random_state,
            stratify=labels
        )
        
        # Further split training into train/val
        X_train, X_val, y_train, y_val = train_test_split(
            X_train,
            y_train,
            test_size=val_size / (1 - test_size),
            random_state=self.random_state,
            stratify=y_train
        )
        
        return {
            'texts': texts,
            'processed_texts': processed_texts,
            'tokenized_texts': tokenized_texts,
            'labels': labels,
            'train_idx': X_train,
            'val_idx': X_val,
            'test_idx': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test
        }
    
    def extract_features(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract features from prepared data.
        
        Args:
            data: Prepared data dictionary
            
        Returns:
            Data dictionary with features added
        """
        logger.info("Extracting TF-IDF features...")
        
        # Get train/test processed texts
        train_texts = [data['processed_texts'][i] for i in data['train_idx']]
        val_texts = [data['processed_texts'][i] for i in data['val_idx']]
        test_texts = [data['processed_texts'][i] for i in data['test_idx']]
        
        # Fit TF-IDF on training data
        self.tfidf_extractor.fit(train_texts)
        
        # Transform all sets
        data['X_train_tfidf'] = self.tfidf_extractor.transform(train_texts)
        data['X_val_tfidf'] = self.tfidf_extractor.transform(val_texts)
        data['X_test_tfidf'] = self.tfidf_extractor.transform(test_texts)
        
        # Extract stylometric features
        logger.info("Extracting stylometric features...")
        train_raw = [data['texts'][i] for i in data['train_idx']]
        val_raw = [data['texts'][i] for i in data['val_idx']]
        test_raw = [data['texts'][i] for i in data['test_idx']]
        
        data['X_train_style'] = self.style_extractor.transform(train_raw)
        data['X_val_style'] = self.style_extractor.transform(val_raw)
        data['X_test_style'] = self.style_extractor.transform(test_raw)
        
        # Save TF-IDF vectorizer
        self.tfidf_extractor.save(self.output_dir / "features" / "tfidf_vectorizer.joblib")
        
        return data
    
    def train_classical_models(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train classical ML models.
        
        Args:
            data: Data dictionary with features
            
        Returns:
            Dictionary with trained models and metrics
        """
        logger.info("=" * 60)
        logger.info("Training Classical ML Models")
        logger.info("=" * 60)
        
        models = {
            'logistic_regression': LogisticRegressionModel(),
            'naive_bayes': NaiveBayesModel(),
            'random_forest': RandomForestModel(n_estimators=100),
            'adaboost': AdaBoostModel(n_estimators=200, learning_rate=0.1, base_max_depth=2)
        }
        
        X_train = data['X_train_tfidf']
        X_test = data['X_test_tfidf']
        y_train = np.array(data['y_train'])
        y_test = np.array(data['y_test'])
        
        results = {}
        
        for name, model in models.items():
            logger.info(f"\nTraining {name}...")
            
            # Train
            model.fit(X_train, y_train)
            
            # Evaluate
            metrics = model.evaluate(X_test, y_test)
            
            logger.info(f"  Accuracy:  {metrics.accuracy:.4f}")
            logger.info(f"  Precision: {metrics.precision:.4f}")
            logger.info(f"  Recall:    {metrics.recall:.4f}")
            logger.info(f"  F1 Score:  {metrics.f1:.4f}")
            logger.info(f"  ROC-AUC:   {metrics.roc_auc:.4f}")
            
            # Save model
            model.save(self.output_dir / "classical" / f"{name}.joblib")
            
            results[name] = {
                'model': model,
                'metrics': metrics.to_dict()
            }
        
        self.results['classical'] = results
        return results
    
    def train_deep_learning_models(
        self,
        data: Dict[str, Any],
        epochs: int = 10,
        batch_size: int = 32
    ) -> Dict[str, Any]:
        """
        Train deep learning models.
        
        Args:
            data: Data dictionary
            epochs: Training epochs
            batch_size: Batch size
            
        Returns:
            Dictionary with trained models and metrics
        """
        logger.info("=" * 60)
        logger.info("Training Deep Learning Models")
        logger.info("=" * 60)
        
        # Prepare tokenized data
        train_tokens = [data['tokenized_texts'][i] for i in data['train_idx']]
        val_tokens = [data['tokenized_texts'][i] for i in data['val_idx']]
        test_tokens = [data['tokenized_texts'][i] for i in data['test_idx']]
        
        y_train = data['y_train']
        y_val = data['y_val']
        y_test = data['y_test']
        
        models_config = [
            ('lstm', {'model_type': 'lstm', 'bidirectional': False}),
            ('bilstm', {'model_type': 'lstm', 'bidirectional': True}),
        ]
        
        results = {}
        
        for name, config in models_config:
            logger.info(f"\nTraining {name}...")
            
            try:
                model = DeepLearningModel(
                    vocab_size=20000,
                    embedding_dim=200,
                    hidden_dim=128,
                    epochs=epochs,
                    batch_size=batch_size,
                    **config
                )
                
                # Train
                model.fit(train_tokens, y_train, val_tokens, y_val)
                
                # Evaluate
                predictions = model.predict(test_tokens)
                probabilities = model.predict_proba(test_tokens)[:, 1]
                
                metrics = {
                    'accuracy': accuracy_score(y_test, predictions),
                    'precision': precision_score(y_test, predictions, zero_division=0),
                    'recall': recall_score(y_test, predictions, zero_division=0),
                    'f1_score': f1_score(y_test, predictions, zero_division=0),
                    'roc_auc': roc_auc_score(y_test, probabilities)
                }
                
                logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
                logger.info(f"  F1 Score:  {metrics['f1_score']:.4f}")
                
                # Save model
                model.save(self.output_dir / "deep_learning" / name)
                
                results[name] = {
                    'model': model,
                    'metrics': metrics
                }
                
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                continue
        
        self.results['deep_learning'] = results
        return results
    
    def train_bert_model(
        self,
        data: Dict[str, Any],
        model_name: str = "bert-base-uncased",
        epochs: int = 3
    ) -> Dict[str, Any]:
        """
        Train BERT-based model.
        
        Args:
            data: Data dictionary
            model_name: Pre-trained model name
            epochs: Training epochs
            
        Returns:
            Dictionary with trained model and metrics
        """
        logger.info("=" * 60)
        logger.info("Training BERT Model")
        logger.info("=" * 60)
        
        try:
            from src.models import BERTClassifier
        except ImportError:
            logger.warning("Transformers not available. Skipping BERT training.")
            return {}
        
        # Get raw texts
        train_texts = [data['texts'][i] for i in data['train_idx']]
        val_texts = [data['texts'][i] for i in data['val_idx']]
        test_texts = [data['texts'][i] for i in data['test_idx']]
        
        y_train = data['y_train']
        y_val = data['y_val']
        y_test = data['y_test']
        
        try:
            logger.info(f"Training {model_name}...")
            
            classifier = BERTClassifier(
                model_name=model_name,
                epochs=epochs,
                batch_size=16,
                max_length=256
            )
            
            # Train
            classifier.fit(train_texts, y_train, val_texts, y_val)
            
            # Evaluate
            predictions = classifier.predict(test_texts)
            probabilities = classifier.predict_proba(test_texts)[:, 1]
            
            metrics = {
                'accuracy': accuracy_score(y_test, predictions),
                'precision': precision_score(y_test, predictions, zero_division=0),
                'recall': recall_score(y_test, predictions, zero_division=0),
                'f1_score': f1_score(y_test, predictions, zero_division=0),
                'roc_auc': roc_auc_score(y_test, probabilities)
            }
            
            logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
            logger.info(f"  F1 Score:  {metrics['f1_score']:.4f}")
            logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
            
            # Save model
            classifier.save(self.output_dir / "transformers" / "bert")
            
            self.results['bert'] = {
                'model': classifier,
                'metrics': metrics
            }
            
            return self.results['bert']
            
        except Exception as e:
            logger.error(f"Error training BERT: {e}")
            return {}
    
    def save_results(self):
        """Save training results to file."""
        results_path = self.output_dir / "training_results.json"
        
        # Convert to serializable format
        serializable = {}
        for category, models in self.results.items():
            serializable[category] = {}
            for model_name, data in models.items():
                serializable[category][model_name] = data.get('metrics', {})
        
        with open(results_path, 'w') as f:
            json.dump(serializable, f, indent=2)
        
        logger.info(f"Results saved to {results_path}")
    
    def save_metrics_to_db(self):
        """Save metrics to database."""
        db = get_database()
        
        for category, models in self.results.items():
            for model_name, data in models.items():
                metrics = data.get('metrics', {})
                
                db.save_model_metrics(
                    model_name=model_name,
                    accuracy=metrics.get('accuracy', 0),
                    precision=metrics.get('precision', 0),
                    recall=metrics.get('recall', 0),
                    f1_score=metrics.get('f1_score', 0),
                    roc_auc=metrics.get('roc_auc', 0),
                    feature_type='tfidf'
                )
        
        logger.info("Metrics saved to database")
    
    def print_summary(self):
        """Print training summary."""
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING SUMMARY")
        logger.info("=" * 60)
        
        all_models = []
        
        for category, models in self.results.items():
            for model_name, data in models.items():
                metrics = data.get('metrics', {})
                all_models.append({
                    'name': model_name,
                    'category': category,
                    'accuracy': metrics.get('accuracy', 0),
                    'f1': metrics.get('f1_score', metrics.get('f1', 0)),
                    'roc_auc': metrics.get('roc_auc', 0)
                })
        
        # Sort by F1 score
        all_models.sort(key=lambda x: x['f1'], reverse=True)
        
        print("\n{:<25} {:<15} {:<10} {:<10} {:<10}".format(
            "Model", "Category", "Accuracy", "F1", "ROC-AUC"
        ))
        print("-" * 70)
        
        for m in all_models:
            print("{:<25} {:<15} {:<10.4f} {:<10.4f} {:<10.4f}".format(
                m['name'], m['category'], m['accuracy'], m['f1'], m['roc_auc']
            ))
        
        if all_models:
            best = all_models[0]
            print("\n" + "=" * 70)
            print(f"BEST MODEL: {best['name']} (F1: {best['f1']:.4f})")
            print("=" * 70)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Fake News Detection Models')
    parser.add_argument('--data', type=str, help='Path to training data CSV')
    parser.add_argument('--text-col', type=str, default='text', help='Text column name')
    parser.add_argument('--label-col', type=str, default='label', help='Label column name')
    parser.add_argument('--sample-size', type=int, default=2000, help='Sample dataset size')
    parser.add_argument('--epochs', type=int, default=5, help='Training epochs for DL models')
    parser.add_argument('--skip-dl', action='store_true', help='Skip deep learning models')
    parser.add_argument('--skip-bert', action='store_true', help='Skip BERT model')
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("FAKE NEWS DETECTION - MODEL TRAINING")
    logger.info("=" * 60)
    
    # Load data
    data_loader = DataLoader()
    
    if args.data:
        df = data_loader.load_csv(Path(args.data), args.text_col, args.label_col)
    else:
        # Try to load Kaggle dataset
        df = data_loader.load_kaggle_fake_news()
        
        if df is None:
            # Create sample dataset
            logger.info("No dataset found. Creating sample dataset...")
            df = data_loader.create_sample_dataset(args.sample_size)
    
    logger.info(f"Dataset size: {len(df)}")
    logger.info(f"Label distribution: {df['label'].value_counts().to_dict()}")
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Prepare data
    data = trainer.prepare_data(df)
    
    # Extract features
    data = trainer.extract_features(data)
    
    # Train classical models
    trainer.train_classical_models(data)
    
    # Train deep learning models
    if not args.skip_dl:
        trainer.train_deep_learning_models(data, epochs=args.epochs)
    
    # Train BERT (optional)
    if not args.skip_bert:
        try:
            trainer.train_bert_model(data, epochs=min(args.epochs, 3))
        except Exception as e:
            logger.warning(f"BERT training skipped: {e}")
    
    # Save results
    trainer.save_results()
    trainer.save_metrics_to_db()
    trainer.print_summary()
    
    logger.info("\nTraining complete!")
    logger.info(f"Models saved to: {trainer.output_dir}")


if __name__ == "__main__":
    main()
