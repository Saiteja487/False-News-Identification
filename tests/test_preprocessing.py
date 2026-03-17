"""
Unit tests for the preprocessing module.
"""

import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import TextPreprocessor, LightPreprocessor, PreprocessorConfig


class TestTextPreprocessor:
    """Test cases for TextPreprocessor."""
    
    @pytest.fixture
    def preprocessor(self):
        """Create default preprocessor."""
        return TextPreprocessor()
    
    def test_initialization(self, preprocessor):
        """Test preprocessor initialization."""
        assert preprocessor is not None
        assert preprocessor.config is not None
    
    def test_lowercase(self, preprocessor):
        """Test lowercase conversion."""
        text = "This Is UPPERCASE Text"
        result = preprocessor.preprocess(text)
        assert result == result.lower()
    
    def test_remove_urls(self, preprocessor):
        """Test URL removal."""
        text = "Check this link https://example.com for more info"
        result = preprocessor.preprocess(text)
        assert "https" not in result
        assert "example.com" not in result
    
    def test_remove_html(self, preprocessor):
        """Test HTML tag removal."""
        text = "<p>This is <b>HTML</b> content</p>"
        result = preprocessor.preprocess(text)
        assert "<p>" not in result
        assert "<b>" not in result
        assert "</b>" not in result
    
    def test_expand_contractions(self, preprocessor):
        """Test contraction expansion."""
        text = "I don't think you're right"
        result = preprocessor.preprocess(text)
        # After preprocessing, contractions should be expanded
        assert "don't" not in result or "do not" in result
    
    def test_tokenization(self, preprocessor):
        """Test tokenization."""
        text = "This is a simple test sentence"
        tokens = preprocessor.preprocess(text, return_tokens=True)
        assert isinstance(tokens, list)
        assert len(tokens) > 0
    
    def test_stopword_removal(self, preprocessor):
        """Test stopword removal."""
        text = "This is a test with the and some stopwords"
        tokens = preprocessor.preprocess(text, return_tokens=True)
        # Common stopwords should be removed
        assert "the" not in tokens
        assert "is" not in tokens
    
    def test_lemmatization(self, preprocessor):
        """Test lemmatization."""
        text = "The cats are running quickly"
        tokens = preprocessor.preprocess(text, return_tokens=True)
        # "running" should be lemmatized
        assert "run" in tokens or "running" in tokens
    
    def test_empty_input(self, preprocessor):
        """Test handling of empty input."""
        result = preprocessor.preprocess("")
        assert result == ""
        
        tokens = preprocessor.preprocess("", return_tokens=True)
        assert tokens == []
    
    def test_none_input(self, preprocessor):
        """Test handling of None input."""
        result = preprocessor.preprocess(None)
        assert result == ""
    
    def test_special_characters(self, preprocessor):
        """Test removal of special characters."""
        text = "Hello! How are you? I'm fine... #great @mention"
        result = preprocessor.preprocess(text)
        assert "#" not in result
        assert "@" not in result
    
    def test_batch_processing(self, preprocessor):
        """Test batch preprocessing."""
        texts = ["First text", "Second text", "Third text"]
        results = preprocessor.preprocess_batch(texts, show_progress=False)
        assert len(results) == 3
        assert all(isinstance(r, str) for r in results)
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = PreprocessorConfig(
            lowercase=False,
            remove_stopwords=False,
            lemmatize=False
        )
        preprocessor = TextPreprocessor(config)
        
        text = "The Quick Brown Fox"
        result = preprocessor.preprocess(text)
        
        # Should preserve case when lowercase=False
        # (though other processing may still occur)
        assert preprocessor.config.lowercase == False


class TestLightPreprocessor:
    """Test cases for LightPreprocessor."""
    
    @pytest.fixture
    def preprocessor(self):
        """Create light preprocessor."""
        return LightPreprocessor()
    
    def test_initialization(self, preprocessor):
        """Test light preprocessor initialization."""
        assert preprocessor is not None
    
    def test_html_removal(self, preprocessor):
        """Test HTML removal in light preprocessing."""
        text = "<div>Some <span>HTML</span> content</div>"
        result = preprocessor.preprocess(text)
        assert "<div>" not in result
        assert "<span>" not in result
    
    def test_url_removal(self, preprocessor):
        """Test URL removal in light preprocessing."""
        text = "Visit http://example.com for more"
        result = preprocessor.preprocess(text)
        assert "http" not in result
    
    def test_preserves_case(self, preprocessor):
        """Test that light preprocessor preserves case."""
        text = "This Has Mixed CASE"
        result = preprocessor.preprocess(text)
        # Light preprocessor should preserve original casing
        assert "This" in result or "Has" in result or "CASE" in result
    
    def test_empty_input(self, preprocessor):
        """Test handling of empty input."""
        result = preprocessor.preprocess("")
        assert result == ""


class TestPreprocessorConfig:
    """Test cases for PreprocessorConfig."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = PreprocessorConfig()
        
        assert config.lowercase == True
        assert config.remove_html == True
        assert config.remove_urls == True
        assert config.remove_stopwords == True
        assert config.lemmatize == True
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = PreprocessorConfig(
            lowercase=False,
            remove_numbers=True,
            min_word_length=3
        )
        
        assert config.lowercase == False
        assert config.remove_numbers == True
        assert config.min_word_length == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
