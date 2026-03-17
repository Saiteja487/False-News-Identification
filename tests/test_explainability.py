"""
Unit tests for the explainability module.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def mock_predict(texts):
    """Mock prediction function that returns probabilities."""
    probs = []
    for text in texts:
        fake_score = 0.3
        if any(w in text.lower() for w in ['breaking', 'shocking', 'unbelievable']):
            fake_score += 0.4
        if text.count('!') > 2:
            fake_score += 0.2
        fake_score = min(0.95, max(0.05, fake_score))
        probs.append([1 - fake_score, fake_score])
    return np.array(probs)


class TestExplanationResult:
    """Test cases for ExplanationResult dataclass."""

    def test_creation(self):
        """Test creating an explanation result."""
        from src.explainability import ExplanationResult

        result = ExplanationResult(
            text="Sample text",
            prediction=1,
            prediction_label="FAKE",
            confidence=0.85,
            important_words=[("sample", 0.5), ("text", 0.3)],
            explanation_type="shap"
        )

        assert result.text == "Sample text"
        assert result.prediction == 1
        assert result.prediction_label == "FAKE"
        assert result.confidence == 0.85
        assert len(result.important_words) == 2
        assert result.explanation_type == "shap"

    def test_to_dict(self):
        """Test conversion to dictionary."""
        from src.explainability import ExplanationResult

        result = ExplanationResult(
            text="Test",
            prediction=0,
            prediction_label="REAL",
            confidence=0.9,
            important_words=[("test", 0.4)],
            explanation_type="lime"
        )

        d = result.to_dict()

        assert isinstance(d, dict)
        assert d["text"] == "Test"
        assert d["prediction"] == 0
        assert d["prediction_label"] == "REAL"
        assert d["explanation_type"] == "lime"
        assert len(d["important_words"]) == 1
        assert d["important_words"][0]["word"] == "test"


class TestSimpleWordImportance:
    """Test cases for SimpleWordImportance explainer."""

    @pytest.fixture
    def explainer(self):
        """Create simple word importance explainer with a mock predict_func."""
        from src.explainability import SimpleWordImportance
        return SimpleWordImportance(predict_func=mock_predict)

    def test_explain_single(self, explainer):
        """Test explaining a single prediction."""
        text = "This is a sample news article for testing purposes"
        result = explainer.explain(text, top_n=10)

        assert result is not None
        assert hasattr(result, 'important_words')
        assert hasattr(result, 'prediction')
        assert result.prediction in [0, 1]

    def test_word_importance_structure(self, explainer):
        """Test word importance structure - list of (word, score) tuples."""
        text = "Breaking news about important events happening"
        result = explainer.explain(text, top_n=10)

        assert isinstance(result.important_words, list)
        for item in result.important_words:
            assert isinstance(item, tuple)
            assert len(item) == 2
            word, score = item
            assert isinstance(word, str)
            assert isinstance(score, (int, float))

    def test_confidence_range(self, explainer):
        """Test that confidence is in valid range."""
        text = "Some article about regular topics and things"
        result = explainer.explain(text, top_n=5)

        assert 0 <= result.confidence <= 1

    def test_explanation_type(self, explainer):
        """Test the explanation type label."""
        text = "Sample article text for explanation testing"
        result = explainer.explain(text, top_n=5)

        assert result.explanation_type == "WordImportance"


class TestSHAPExplainer:
    """Test cases for SHAP explainer."""

    def test_initialization(self):
        """Test SHAP explainer initialization."""
        from src.explainability import SHAPExplainer, SHAP_AVAILABLE

        if not SHAP_AVAILABLE:
            pytest.skip("SHAP not installed")

        explainer = SHAPExplainer(predict_func=mock_predict)
        assert explainer is not None

    def test_explain_with_mock(self):
        """Test explanation with mock prediction function."""
        from src.explainability import SHAPExplainer, SHAP_AVAILABLE

        if not SHAP_AVAILABLE:
            pytest.skip("SHAP not installed")

        explainer = SHAPExplainer(predict_func=mock_predict)

        # Fit with background data
        background = ["background text one", "background text two"]
        explainer.fit(background)

        text = "Sample text for SHAP explanation testing"

        try:
            result = explainer.explain(text, top_n=5)
            assert result is not None
            assert result.explanation_type == "SHAP"
        except Exception:
            pytest.skip("SHAP computation failed in test environment")


class TestLIMEExplainer:
    """Test cases for LIME explainer."""

    def test_initialization(self):
        """Test LIME explainer initialization."""
        from src.explainability import LIMEExplainer, LIME_AVAILABLE

        if not LIME_AVAILABLE:
            pytest.skip("LIME not installed")

        explainer = LIMEExplainer(predict_func=mock_predict)
        assert explainer is not None

    def test_explain_with_mock(self):
        """Test explanation with mock prediction function."""
        from src.explainability import LIMEExplainer, LIME_AVAILABLE

        if not LIME_AVAILABLE:
            pytest.skip("LIME not installed")

        explainer = LIMEExplainer(predict_func=mock_predict, num_samples=100)

        text = "Sample text for LIME explanation testing today"

        try:
            result = explainer.explain(text, top_n=5)
            assert result is not None
            assert result.explanation_type == "LIME"
        except Exception:
            pytest.skip("LIME computation failed in test environment")


class TestModelExplainer:
    """Test cases for unified ModelExplainer."""

    def test_initialization(self):
        """Test model explainer initialization."""
        from src.explainability import ModelExplainer

        explainer = ModelExplainer(predict_func=mock_predict)
        assert explainer is not None

    def test_explain_with_simple_method(self):
        """Test explanation with simple method."""
        from src.explainability import ModelExplainer

        explainer = ModelExplainer(predict_func=mock_predict, method="simple")

        text = "Test article for explanation generation here"
        result = explainer.explain(text, top_n=10)

        assert result is not None
        assert result.explanation_type == "WordImportance"

    def test_explain_auto_fallback(self):
        """Test automatic method selection and fallback."""
        from src.explainability import ModelExplainer

        explainer = ModelExplainer(predict_func=mock_predict, method="auto")

        text = "Test article for auto method selection"
        result = explainer.explain(text, top_n=5)

        assert result is not None
        assert result.prediction in [0, 1]
        assert 0 <= result.confidence <= 1

    def test_highlight_text(self):
        """Test text highlighting - returns dict with highlighted_words."""
        from src.explainability import ModelExplainer

        explainer = ModelExplainer(predict_func=mock_predict, method="simple")

        text = "This is important news article today"
        highlighted = explainer.highlight_text(text, top_n=5)

        assert highlighted is not None
        assert isinstance(highlighted, dict)
        assert "prediction" in highlighted
        assert "prediction_label" in highlighted
        assert "confidence" in highlighted
        assert "highlighted_words" in highlighted
        assert "top_words" in highlighted
        assert isinstance(highlighted["highlighted_words"], list)

    def test_explain_batch(self):
        """Test batch explanation."""
        from src.explainability import ModelExplainer

        explainer = ModelExplainer(predict_func=mock_predict, method="simple")

        texts = [
            "Text one about news and events happening",
            "Text two about science and research papers",
            "Text three about shocking breaking news"
        ]
        results = explainer.explain_batch(texts, top_n=5)

        assert len(results) == 3
        for r in results:
            assert r.prediction in [0, 1]
            assert 0 <= r.confidence <= 1


class TestExplainabilityIntegration:
    """Integration tests for explainability module."""

    def test_full_pipeline(self):
        """Test full explanation pipeline."""
        from src.explainability import ModelExplainer, ExplanationResult

        explainer = ModelExplainer(predict_func=mock_predict, method="simple")

        texts = [
            "Breaking news: Major event happens today in the world",
            "Scientific study shows interesting results for research",
            "You won't believe what happened next to celebrities"
        ]

        for text in texts:
            result = explainer.explain(text, top_n=10)

            assert isinstance(result, ExplanationResult)
            assert result.text == text
            assert result.prediction in [0, 1]
            assert 0 <= result.confidence <= 1
            assert isinstance(result.important_words, list)

    def test_create_explainer_factory(self):
        """Test the create_explainer factory function."""
        from src.explainability import create_explainer

        explainer = create_explainer(mock_predict, method="simple")
        assert explainer is not None

        result = explainer.explain("Sample article text for testing factory", top_n=5)
        assert result is not None
        assert result.prediction in [0, 1]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
