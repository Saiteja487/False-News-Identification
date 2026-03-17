"""
Unit tests for the ML models.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestClassicalModels:
    """Test cases for classical ML models."""
    
    @pytest.fixture
    def sample_data(self):
        """Generate sample training data."""
        np.random.seed(42)
        X_train = np.random.rand(100, 50)
        y_train = np.random.randint(0, 2, 100)
        X_test = np.random.rand(20, 50)
        y_test = np.random.randint(0, 2, 20)
        return X_train, y_train, X_test, y_test
    
    def test_logistic_regression_model(self, sample_data):
        """Test Logistic Regression model."""
        from src.models import LogisticRegressionModel
        
        X_train, y_train, X_test, y_test = sample_data
        
        model = LogisticRegressionModel()
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)
        assert all(p in [0, 1] for p in predictions)
        
        probabilities = model.predict_proba(X_test)
        assert probabilities.shape[0] == len(X_test)
        assert all(0 <= p <= 1 for p in probabilities[:, 1])
    
    def test_naive_bayes_model(self, sample_data):
        """Test Naive Bayes model."""
        from src.models import NaiveBayesModel
        
        X_train, y_train, X_test, y_test = sample_data
        
        # Naive Bayes requires non-negative features
        X_train = np.abs(X_train)
        X_test = np.abs(X_test)
        
        model = NaiveBayesModel()
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)
    
    def test_random_forest_model(self, sample_data):
        """Test Random Forest model."""
        from src.models import RandomForestModel
        
        X_train, y_train, X_test, y_test = sample_data
        
        model = RandomForestModel(n_estimators=10)
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)
        
        # Test feature importance
        feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]
        importance = model.get_feature_importance(feature_names)
        assert len(importance) > 0
    
    def test_svm_model(self, sample_data):
        """Test SVM model."""
        from src.models import SVMModel
        
        X_train, y_train, X_test, y_test = sample_data
        
        model = SVMModel()
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)
    
    def test_model_evaluation(self, sample_data):
        """Test model evaluation metrics."""
        from src.models import LogisticRegressionModel
        
        X_train, y_train, X_test, y_test = sample_data
        
        model = LogisticRegressionModel()
        model.fit(X_train, y_train)
        
        metrics = model.evaluate(X_test, y_test)
        
        assert hasattr(metrics, 'accuracy')
        assert hasattr(metrics, 'precision')
        assert hasattr(metrics, 'recall')
        assert hasattr(metrics, 'f1')
        assert 0 <= metrics.accuracy <= 1
    
    def test_model_save_load(self, sample_data, tmp_path):
        """Test model saving and loading."""
        from src.models import LogisticRegressionModel
        
        X_train, y_train, X_test, _ = sample_data
        
        # Train and save
        model = LogisticRegressionModel()
        model.fit(X_train, y_train)
        
        save_path = tmp_path / "model.pkl"
        model.save(str(save_path))
        
        # Load and predict
        loaded_model = LogisticRegressionModel()
        loaded_model.load(str(save_path))
        
        predictions = loaded_model.predict(X_test)
        assert len(predictions) == len(X_test)
    
    def test_ensemble_model(self, sample_data):
        """Test ensemble model."""
        from src.models import ClassicalModelEnsemble
        
        X_train, y_train, X_test, y_test = sample_data
        
        ensemble = ClassicalModelEnsemble()
        ensemble.fit(X_train, y_train)
        
        predictions = ensemble.predict(X_test)
        assert len(predictions) == len(X_test)
        
        probabilities = ensemble.predict_proba(X_test)
        assert probabilities.shape[0] == len(X_test)
    
    def test_adaboost_model(self, sample_data):
        """Test AdaBoost model (primary classifier)."""
        from src.models import AdaBoostModel
        
        X_train, y_train, X_test, y_test = sample_data
        
        model = AdaBoostModel(n_estimators=50, learning_rate=0.1, base_max_depth=2)
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)
        assert all(p in [0, 1] for p in predictions)
        
        probabilities = model.predict_proba(X_test)
        assert probabilities.shape[0] == len(X_test)
        assert probabilities.shape[1] == 2
        assert all(0 <= p <= 1 for p in probabilities[:, 1])
    
    def test_adaboost_feature_importance(self, sample_data):
        """Test AdaBoost feature importance extraction."""
        from src.models import AdaBoostModel
        
        X_train, y_train, X_test, _ = sample_data
        
        model = AdaBoostModel(n_estimators=50)
        model.fit(X_train, y_train)
        
        feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]
        importance = model.get_feature_importance(feature_names=feature_names)
        assert len(importance) > 0
        assert isinstance(importance[0], tuple)
        assert all(v >= 0 for _, v in importance)
    
    def test_adaboost_evaluate(self, sample_data):
        """Test AdaBoost evaluation metrics."""
        from src.models import AdaBoostModel
        
        X_train, y_train, X_test, y_test = sample_data
        
        model = AdaBoostModel(n_estimators=50)
        model.fit(X_train, y_train)
        
        metrics = model.evaluate(X_test, y_test)
        assert hasattr(metrics, 'accuracy')
        assert hasattr(metrics, 'f1')
        assert hasattr(metrics, 'roc_auc')
        assert 0 <= metrics.accuracy <= 1
    
    def test_adaboost_save_load(self, sample_data, tmp_path):
        """Test AdaBoost model persistence."""
        from src.models import AdaBoostModel
        
        X_train, y_train, X_test, _ = sample_data
        
        model = AdaBoostModel(n_estimators=50)
        model.fit(X_train, y_train)
        original_preds = model.predict(X_test)
        
        save_path = tmp_path / "adaboost.joblib"
        model.save(str(save_path))
        
        loaded_model = AdaBoostModel()
        loaded_model.load(str(save_path))
        loaded_preds = loaded_model.predict(X_test)
        
        assert np.array_equal(original_preds, loaded_preds)
    
    def test_adaboost_cross_validate(self, sample_data):
        """Test AdaBoost cross-validation."""
        from src.models import AdaBoostModel
        
        X_train, y_train, _, _ = sample_data
        
        model = AdaBoostModel(n_estimators=50)
        cv_results = model.cross_validate(X_train, y_train, cv=3)
        
        assert 'accuracy_mean' in cv_results
        assert 'accuracy_std' in cv_results
        assert 'f1_mean' in cv_results


class TestDeepLearningModels:
    """Test cases for deep learning models."""
    
    @pytest.fixture(autouse=True)
    def check_torch(self):
        """Skip deep learning tests if torch is not installed."""
        pytest.importorskip("torch", reason="PyTorch not installed")
    
    @pytest.fixture
    def sample_text_data(self):
        """Generate sample text data."""
        texts = [
            "This is a sample fake news article with sensational claims",
            "A legitimate news report about current events today",
            "Breaking news that seems too good to be true",
            "Scientific study reveals new findings in research"
        ] * 10  # Repeat for more samples
        
        labels = [1, 0, 1, 0] * 10
        return texts, labels
    
    def test_vocabulary_creation(self):
        """Test vocabulary building."""
        from src.models.deep_learning_models import Vocabulary
        
        texts = [
            ["hello", "world"],
            ["hello", "there"],
            ["world", "news"]
        ]
        
        vocab = Vocabulary(min_freq=1)
        vocab.build(texts)
        
        assert len(vocab) > 0
        assert vocab.word2idx.get("hello", 1) > 0
        assert vocab.word2idx.get("unknown_word_xyz", 1) == 1  # UNK index
    
    def test_text_dataset(self):
        """Test TextDataset creation."""
        from src.models.deep_learning_models import TextDataset, Vocabulary
        
        texts = [["hello", "world"], ["test", "text"]]
        labels = [0, 1]
        
        vocab = Vocabulary(min_freq=1)
        vocab.build(texts)
        
        dataset = TextDataset(texts, labels, vocab, max_length=10)
        
        assert len(dataset) == 2
        
        sample, label = dataset[0]
        assert len(sample) == 10
    
    def test_lstm_classifier_forward(self):
        """Test LSTM classifier forward pass."""
        import torch
        from src.models.deep_learning_models import LSTMClassifier
        
        vocab_size = 1000
        embedding_dim = 100
        hidden_dim = 128
        
        model = LSTMClassifier(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_classes=2
        )
        
        # Create dummy batch
        batch_size = 4
        seq_length = 20
        x = torch.randint(0, vocab_size, (batch_size, seq_length))
        
        output = model(x)
        
        assert output.shape == (batch_size, 2)
    
    def test_cnn_classifier_forward(self):
        """Test CNN classifier forward pass."""
        import torch
        from src.models.deep_learning_models import CNNClassifier
        
        vocab_size = 1000
        embedding_dim = 100
        
        model = CNNClassifier(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            num_classes=2
        )
        
        # Create dummy batch
        batch_size = 4
        seq_length = 50
        x = torch.randint(0, vocab_size, (batch_size, seq_length))
        
        output = model(x)
        
        assert output.shape == (batch_size, 2)


class TestTransformerModels:
    """Test cases for transformer-based models."""
    
    @pytest.fixture(autouse=True)
    def check_transformers(self):
        """Skip transformer tests if transformers/torch not installed."""
        pytest.importorskip("torch", reason="PyTorch not installed")
        pytest.importorskip("transformers", reason="transformers not installed")
    
    def test_bert_dataset_creation(self):
        """Test BERT dataset creation."""
        from src.models.transformer_models import BERTDataset
        from transformers import AutoTokenizer
        
        texts = ["Sample text one", "Sample text two"]
        labels = [0, 1]
        
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        dataset = BERTDataset(texts, labels, tokenizer, max_length=64)
        
        assert len(dataset) == 2
        
        item = dataset[0]
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "label" in item
    
    def test_bert_classifier_initialization(self):
        """Test BERT classifier initialization."""
        from src.models.transformer_models import BERTClassifier
        
        model = BERTClassifier(
            model_name="bert-base-uncased",
            num_labels=2
        )
        
        assert model is not None
        assert model.num_labels == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
