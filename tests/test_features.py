"""
Unit tests for the feature extraction module.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import FeatureConfig


class TestTFIDFExtractor:
    """Test cases for TF-IDF feature extraction."""

    def test_initialization_default(self):
        """Test TF-IDF extractor with default config."""
        from src.features import TFIDFExtractor
        extractor = TFIDFExtractor()
        assert extractor is not None
        assert extractor.config.tfidf_max_features == 10000

    def test_initialization_custom(self):
        """Test TF-IDF extractor with custom config."""
        from src.features import TFIDFExtractor
        config = FeatureConfig(tfidf_max_features=100)
        extractor = TFIDFExtractor(config=config)
        assert extractor is not None
        assert extractor.config.tfidf_max_features == 100

    def test_fit_transform(self):
        """Test fit and transform."""
        from src.features import TFIDFExtractor
        config = FeatureConfig(tfidf_max_features=50)
        extractor = TFIDFExtractor(config=config)

        texts = [
            "This is a sample news article about politics",
            "Another article about sports and games",
            "Technology news about artificial intelligence"
        ]

        features = extractor.fit_transform(texts)

        assert features is not None
        assert features.shape[0] == 3
        assert features.shape[1] <= 50

    def test_transform_after_fit(self):
        """Test transform on new data after fitting."""
        from src.features import TFIDFExtractor
        config = FeatureConfig(tfidf_max_features=50, tfidf_min_df=1)
        extractor = TFIDFExtractor(config=config)

        train_texts = ["Sample training text here now", "Another training example today"]
        extractor.fit(train_texts)

        test_texts = ["New unseen text for testing"]
        features = extractor.transform(test_texts)

        assert features is not None
        assert features.shape[0] == 1

    def test_transform_before_fit_raises(self):
        """Test that transform before fit raises error."""
        from src.features import TFIDFExtractor
        extractor = TFIDFExtractor()

        with pytest.raises(ValueError, match="not fitted"):
            extractor.transform(["some text"])

    def test_get_feature_names(self):
        """Test getting feature names from fitted vectorizer."""
        from src.features import TFIDFExtractor
        extractor = TFIDFExtractor(config=FeatureConfig(tfidf_min_df=1))

        texts = ["hello world today", "hello there now"]
        extractor.fit(texts)

        names = extractor.get_feature_names()
        assert isinstance(names, list)
        assert len(names) > 0
        assert all(isinstance(n, str) for n in names)

    def test_save_load(self, tmp_path):
        """Test saving and loading vectorizer."""
        from src.features import TFIDFExtractor

        extractor = TFIDFExtractor(config=FeatureConfig(tfidf_min_df=1))
        texts = ["sample text for saving", "another sample text document"]
        extractor.fit(texts)

        save_path = tmp_path / "tfidf.joblib"
        extractor.save(save_path)

        loaded = TFIDFExtractor()
        loaded.load(save_path)

        result = loaded.transform(["sample text"])
        assert result is not None
        assert result.shape[0] == 1


class TestWord2VecExtractor:
    """Test cases for Word2Vec feature extraction."""

    @pytest.fixture(autouse=True)
    def check_gensim(self):
        """Skip Word2Vec tests if gensim is not installed."""
        pytest.importorskip("gensim", reason="gensim not installed")

    def test_initialization(self):
        """Test Word2Vec extractor initialization."""
        from src.features import Word2VecExtractor
        extractor = Word2VecExtractor()
        assert extractor is not None

    def test_initialization_custom_config(self):
        """Test Word2Vec extractor with custom config."""
        from src.features import Word2VecExtractor
        config = FeatureConfig(word2vec_dim=50, word2vec_min_count=1)
        extractor = Word2VecExtractor(config=config)
        assert extractor is not None
        assert extractor.config.word2vec_dim == 50

    def test_fit_and_transform(self):
        """Test fitting and transformation."""
        from src.features import Word2VecExtractor
        config = FeatureConfig(word2vec_dim=50, word2vec_min_count=1)
        extractor = Word2VecExtractor(config=config)

        texts = [
            ["this", "is", "sample", "text"],
            ["another", "sample", "document"],
            ["more", "text", "for", "training"]
        ]

        extractor.fit(texts)
        features = extractor.transform(texts)

        assert features is not None
        assert features.shape[0] == 3
        assert features.shape[1] == 50

    def test_fit_transform(self):
        """Test fit_transform convenience method."""
        from src.features import Word2VecExtractor
        config = FeatureConfig(word2vec_dim=50, word2vec_min_count=1)
        extractor = Word2VecExtractor(config=config)

        texts = [
            ["this", "is", "sample"],
            ["another", "example", "here"]
        ]

        features = extractor.fit_transform(texts)
        assert features.shape == (2, 50)

    def test_document_vector_known_word(self):
        """Test internal document vectorization."""
        from src.features import Word2VecExtractor
        config = FeatureConfig(word2vec_dim=50, word2vec_min_count=1)
        extractor = Word2VecExtractor(config=config)

        texts = [
            ["this", "is", "sample"],
            ["another", "example"]
        ]

        extractor.fit(texts)
        vector = extractor._document_vector(["this", "is", "test"])

        assert vector is not None
        assert len(vector) == 50

    def test_document_vector_unknown_words(self):
        """Test document vector for completely unknown words returns zeros."""
        from src.features import Word2VecExtractor
        config = FeatureConfig(word2vec_dim=50, word2vec_min_count=1)
        extractor = Word2VecExtractor(config=config)

        texts = [["hello", "world"]]
        extractor.fit(texts)

        vector = extractor._document_vector(["xyz_unknown_abc", "qqq_unknown_zzz"])
        assert vector is not None
        assert len(vector) == 50
        assert np.allclose(vector, 0.0)


class TestStyleFeatureExtractor:
    """Test cases for stylometric feature extraction."""

    def test_initialization(self):
        """Test style feature extractor initialization."""
        from src.features import StyleFeatureExtractor
        extractor = StyleFeatureExtractor()
        assert extractor is not None

    def test_extract_features_single(self):
        """Test feature extraction on a single text."""
        from src.features import StyleFeatureExtractor
        extractor = StyleFeatureExtractor()

        text = "This is a SHOCKING news article! Can you believe it? Read more..."
        features = extractor.extract_features(text)

        assert features is not None
        assert isinstance(features, dict)
        assert "word_count" in features
        assert "exclamation_count" in features
        assert "caps_ratio" in features
        assert "emotional_words_ratio" in features

    def test_transform_batch(self):
        """Test batch feature extraction (transform method)."""
        from src.features import StyleFeatureExtractor
        extractor = StyleFeatureExtractor()

        texts = [
            "Breaking news: Major event happens!",
            "Normal article about regular topics.",
            "YOU WON'T BELIEVE WHAT HAPPENED!!!"
        ]

        features = extractor.transform(texts)

        assert features is not None
        assert isinstance(features, np.ndarray)
        assert features.shape[0] == 3
        assert features.shape[1] == 18  # 18 stylometric features

    def test_punctuation_features(self):
        """Test punctuation-based features."""
        from src.features import StyleFeatureExtractor
        extractor = StyleFeatureExtractor()

        text_exclaim = "Wow!!! This is amazing!!!"
        text_normal = "This is a normal sentence."

        features_exclaim = extractor.extract_features(text_exclaim)
        features_normal = extractor.extract_features(text_normal)

        assert features_exclaim["exclamation_count"] > features_normal["exclamation_count"]

    def test_empty_text(self):
        """Test handling of empty text."""
        from src.features import StyleFeatureExtractor
        extractor = StyleFeatureExtractor()

        features = extractor.extract_features("")
        assert features is not None
        assert isinstance(features, dict)
        assert features["word_count"] == 0

    def test_get_feature_names(self):
        """Test getting feature names."""
        from src.features import StyleFeatureExtractor
        extractor = StyleFeatureExtractor()

        names = extractor.get_feature_names()
        assert isinstance(names, list)
        assert len(names) == 18
        assert "word_count" in names


class TestFeatureEngineer:
    """Test cases for unified FeatureEngineer class."""

    def test_initialization(self):
        """Test feature engineer initialization."""
        from src.features import FeatureEngineer
        engineer = FeatureEngineer()
        assert engineer is not None

    def test_tfidf_mode(self):
        """Test TF-IDF feature extraction via FeatureEngineer."""
        from src.features import FeatureEngineer
        config = FeatureConfig(tfidf_min_df=1)
        engineer = FeatureEngineer(config=config)

        texts = [
            "Sample text one about politics and news events today",
            "Sample text two discussing sports and entertainment",
            "Sample text three covering science and technology advances"
        ]
        engineer.fit(texts)
        features = engineer.transform(texts, feature_type='tfidf')

        assert features is not None
        assert features.shape[0] == 3

    def test_stylometric_mode(self):
        """Test stylometric feature extraction via FeatureEngineer."""
        from src.features import FeatureEngineer
        config = FeatureConfig(tfidf_min_df=1)
        engineer = FeatureEngineer(config=config)

        texts = ["Sample news article text", "Another article here now", "Third text sample document"]
        engineer.fit(texts)
        features = engineer.transform(texts, feature_type='stylometric')

        assert features is not None
        assert features.shape[0] == 3

    def test_combined_mode(self):
        """Test combined feature extraction."""
        from src.features import FeatureEngineer
        config = FeatureConfig(tfidf_min_df=1)
        engineer = FeatureEngineer(config=config)

        texts = [
            "Sample news article about important events today",
            "Another article here about sports and games",
            "Third text sample about technology and science"
        ]
        engineer.fit(texts)
        features = engineer.transform(texts, feature_type='combined')

        assert features is not None
        assert features.shape[0] == 3

    def test_save_load(self, tmp_path):
        """Test saving and loading the feature engineer."""
        from src.features import FeatureEngineer
        config = FeatureConfig(tfidf_min_df=1)
        engineer = FeatureEngineer(config=config)

        texts = ["Text one for saving with enough words", "Text two for saving with enough words"]
        engineer.fit(texts)

        engineer.save(tmp_path)

        loaded = FeatureEngineer()
        loaded.load(tmp_path)

        features = loaded.transform(["Test text"], feature_type='tfidf')
        assert features is not None
        assert features.shape[0] == 1


class TestAdvancedFeatures:
    """Test cases for advanced feature extractors."""

    def test_readability_extractor(self):
        """Test readability feature extraction."""
        from src.features import ReadabilityExtractor

        extractor = ReadabilityExtractor()
        text = "This is a simple sentence. Here is another one. Testing readability metrics."
        features = extractor.extract_features(text)

        assert isinstance(features, dict)
        assert len(features) > 0

    def test_readability_batch(self):
        """Test readability batch extraction."""
        from src.features import ReadabilityExtractor

        extractor = ReadabilityExtractor()
        texts = ["First text here.", "Second text here.", "Third text here."]
        features = extractor.transform(texts)

        assert isinstance(features, np.ndarray)
        assert features.shape[0] == 3

    def test_url_feature_extractor(self):
        """Test URL feature extraction."""
        from src.features import URLFeatureExtractor

        extractor = URLFeatureExtractor()
        text = "Check this link https://example.com and also http://test.org for info"
        features = extractor.extract_features(text)

        assert isinstance(features, dict)
        assert features.get("url_count", 0) >= 1

    def test_pos_tag_extractor(self):
        """Test POS tag feature extraction."""
        from src.features import POSTagExtractor

        extractor = POSTagExtractor()
        text = "The quick brown fox jumps over the lazy dog."
        features = extractor.extract_features(text)

        assert isinstance(features, dict)
        assert len(features) > 0

    def test_misspelling_detector(self):
        """Test misspelling detection features."""
        from src.features import MisspellingDetector

        extractor = MisspellingDetector()
        text = "This is a tset with som misspeled wrods in it."
        features = extractor.extract_features(text)

        assert isinstance(features, dict)
        assert "misspelled_ratio" in features
        assert "misspelled_count" in features

    def test_comprehensive_extractor(self):
        """Test comprehensive feature extractor - all supplementary features."""
        from src.features import ComprehensiveFeatureExtractor

        extractor = ComprehensiveFeatureExtractor()
        texts = ["Sample text one for testing", "Sample text two for testing"]
        features = extractor.transform(texts)

        assert isinstance(features, np.ndarray)
        assert features.shape[0] == 2
        assert features.shape[1] > 0

    def test_comprehensive_feature_names(self):
        """Test that feature names are returned."""
        from src.features import ComprehensiveFeatureExtractor

        extractor = ComprehensiveFeatureExtractor()
        names = extractor.get_feature_names()

        assert isinstance(names, list)
        assert len(names) > 0
        assert all(isinstance(n, str) for n in names)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
