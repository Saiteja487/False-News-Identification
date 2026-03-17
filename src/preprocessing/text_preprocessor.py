"""
Text Preprocessing Pipeline for Fake News Detection.
Implements a comprehensive, modular preprocessing pipeline.
"""

import re
import string
import unicodedata
from typing import List, Optional, Union, Callable
from dataclasses import dataclass
import logging

import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import contractions
import emoji

# Download required NLTK data
def download_nltk_data():
    """Download required NLTK resources."""
    resources = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'punkt_tab']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            logging.warning(f"Could not download {resource}: {e}")

download_nltk_data()

# Initialize logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PreprocessorConfig:
    """Configuration for text preprocessing."""
    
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
    custom_stopwords: Optional[List[str]] = None


class TextPreprocessor:
    """
    Comprehensive text preprocessing pipeline for NLP tasks.
    
    This class implements a modular preprocessing pipeline with the following steps:
    1. Unicode normalization
    2. HTML tag removal
    3. URL removal
    4. Email removal
    5. Emoji removal/replacement
    6. Contraction expansion
    7. Lowercasing
    8. Punctuation removal
    9. Number handling
    10. Tokenization
    11. Stop-word removal
    12. Lemmatization
    13. Length filtering
    """
    
    def __init__(self, config: Optional[PreprocessorConfig] = None):
        """
        Initialize the preprocessor with configuration.
        
        Args:
            config: PreprocessorConfig object with preprocessing settings
        """
        self.config = config or PreprocessorConfig()
        
        # Initialize NLTK components
        self.lemmatizer = WordNetLemmatizer()
        
        # Build stopwords set
        self.stopwords = set(stopwords.words('english'))
        if self.config.custom_stopwords:
            self.stopwords.update(self.config.custom_stopwords)
        
        # Compile regex patterns for efficiency
        self._compile_patterns()
        
        logger.info("TextPreprocessor initialized successfully")
    
    def _compile_patterns(self):
        """Compile regex patterns for efficient text processing."""
        
        # HTML tags pattern
        self.html_pattern = re.compile(r'<[^>]+>')
        
        # URL patterns (comprehensive)
        self.url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+|'
            r'www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+|'
            r'(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}'
        )
        
        # Email pattern
        self.email_pattern = re.compile(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        )
        
        # Multiple whitespace pattern
        self.whitespace_pattern = re.compile(r'\s+')
        
        # Number patterns
        self.number_pattern = re.compile(r'\d+')
        
        # Special characters pattern (keep alphanumeric and spaces)
        self.special_chars_pattern = re.compile(r'[^a-zA-Z0-9\s]')
        
        # Repeated characters pattern (e.g., "sooooo" -> "soo")
        self.repeated_chars_pattern = re.compile(r'(.)\1{2,}')
    
    def normalize_unicode(self, text: str) -> str:
        """
        Normalize unicode characters to ASCII equivalents.
        
        Args:
            text: Input text
            
        Returns:
            Normalized text
        """
        # Normalize to NFKD form and encode to ASCII
        normalized = unicodedata.normalize('NFKD', text)
        return normalized.encode('ascii', 'ignore').decode('utf-8')
    
    def remove_html_tags(self, text: str) -> str:
        """
        Remove HTML tags from text.
        
        Args:
            text: Input text with potential HTML
            
        Returns:
            Text with HTML tags removed
        """
        return self.html_pattern.sub(' ', text)
    
    def remove_urls(self, text: str) -> str:
        """
        Remove URLs from text.
        
        Args:
            text: Input text with potential URLs
            
        Returns:
            Text with URLs removed
        """
        return self.url_pattern.sub(' ', text)
    
    def remove_emails(self, text: str) -> str:
        """
        Remove email addresses from text.
        
        Args:
            text: Input text with potential emails
            
        Returns:
            Text with emails removed
        """
        return self.email_pattern.sub(' ', text)
    
    def remove_emojis(self, text: str) -> str:
        """
        Remove emojis from text.
        
        Args:
            text: Input text with potential emojis
            
        Returns:
            Text with emojis removed
        """
        return emoji.replace_emoji(text, replace='')
    
    def expand_contractions(self, text: str) -> str:
        """
        Expand contractions (e.g., "don't" -> "do not").
        
        Args:
            text: Input text with contractions
            
        Returns:
            Text with expanded contractions
        """
        try:
            return contractions.fix(text)
        except Exception:
            return text
    
    def remove_punctuation(self, text: str) -> str:
        """
        Remove punctuation from text.
        
        Args:
            text: Input text
            
        Returns:
            Text with punctuation removed
        """
        # Create translation table
        translator = str.maketrans('', '', string.punctuation)
        return text.translate(translator)
    
    def remove_numbers(self, text: str) -> str:
        """
        Remove numbers from text.
        
        Args:
            text: Input text
            
        Returns:
            Text with numbers removed
        """
        return self.number_pattern.sub(' ', text)
    
    def normalize_whitespace(self, text: str) -> str:
        """
        Normalize multiple whitespaces to single space.
        
        Args:
            text: Input text
            
        Returns:
            Text with normalized whitespace
        """
        return self.whitespace_pattern.sub(' ', text).strip()
    
    def reduce_repeated_characters(self, text: str) -> str:
        """
        Reduce repeated characters (e.g., "soooo" -> "soo").
        
        Args:
            text: Input text
            
        Returns:
            Text with reduced repeated characters
        """
        return self.repeated_chars_pattern.sub(r'\1\1', text)
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        try:
            return word_tokenize(text)
        except Exception:
            # Fallback to simple split if NLTK fails
            return text.split()
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.
        
        Args:
            tokens: List of tokens
            
        Returns:
            Filtered token list
        """
        return [token for token in tokens if token.lower() not in self.stopwords]
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize tokens to their base form.
        
        Args:
            tokens: List of tokens
            
        Returns:
            Lemmatized token list
        """
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def filter_by_length(self, tokens: List[str]) -> List[str]:
        """
        Filter tokens by length constraints.
        
        Args:
            tokens: List of tokens
            
        Returns:
            Filtered token list
        """
        return [
            token for token in tokens
            if self.config.min_word_length <= len(token) <= self.config.max_word_length
        ]
    
    def preprocess(self, text: str, return_tokens: bool = False) -> Union[str, List[str]]:
        """
        Apply full preprocessing pipeline to text.
        
        Args:
            text: Input text to preprocess
            return_tokens: If True, return list of tokens; else return string
            
        Returns:
            Preprocessed text as string or list of tokens
        """
        if not text or not isinstance(text, str):
            return [] if return_tokens else ""
        
        # Step 1: Unicode normalization
        text = self.normalize_unicode(text)
        
        # Step 2: Remove HTML tags
        if self.config.remove_html:
            text = self.remove_html_tags(text)
        
        # Step 3: Remove URLs
        if self.config.remove_urls:
            text = self.remove_urls(text)
        
        # Step 4: Remove emails
        if self.config.remove_emails:
            text = self.remove_emails(text)
        
        # Step 5: Remove emojis
        if self.config.remove_emojis:
            text = self.remove_emojis(text)
        
        # Step 6: Expand contractions
        if self.config.expand_contractions:
            text = self.expand_contractions(text)
        
        # Step 7: Lowercase
        if self.config.lowercase:
            text = text.lower()
        
        # Step 8: Remove punctuation
        if self.config.remove_punctuation:
            text = self.remove_punctuation(text)
        
        # Step 9: Remove numbers
        if self.config.remove_numbers:
            text = self.remove_numbers(text)
        
        # Step 10: Reduce repeated characters
        text = self.reduce_repeated_characters(text)
        
        # Step 11: Normalize whitespace
        text = self.normalize_whitespace(text)
        
        # Step 12: Tokenize
        tokens = self.tokenize(text)
        
        # Step 13: Remove stopwords
        if self.config.remove_stopwords:
            tokens = self.remove_stopwords(tokens)
        
        # Step 14: Lemmatize
        if self.config.lemmatize:
            tokens = self.lemmatize_tokens(tokens)
        
        # Step 15: Filter by length
        tokens = self.filter_by_length(tokens)
        
        if return_tokens:
            return tokens
        
        return ' '.join(tokens)
    
    def preprocess_batch(
        self, 
        texts: List[str], 
        return_tokens: bool = False,
        show_progress: bool = True
    ) -> List[Union[str, List[str]]]:
        """
        Apply preprocessing to a batch of texts.
        
        Args:
            texts: List of input texts
            return_tokens: If True, return list of tokens for each text
            show_progress: Show progress bar
            
        Returns:
            List of preprocessed texts
        """
        if show_progress:
            try:
                from tqdm import tqdm
                texts = tqdm(texts, desc="Preprocessing")
            except ImportError:
                pass
        
        return [self.preprocess(text, return_tokens) for text in texts]
    
    def get_sentence_count(self, text: str) -> int:
        """
        Get the number of sentences in text.
        
        Args:
            text: Input text
            
        Returns:
            Number of sentences
        """
        try:
            return len(sent_tokenize(text))
        except Exception:
            return len(text.split('.'))
    
    def get_word_count(self, text: str) -> int:
        """
        Get the number of words in text.
        
        Args:
            text: Input text
            
        Returns:
            Number of words
        """
        return len(self.tokenize(text))


class LightPreprocessor:
    """
    Lightweight preprocessor for inference/prediction.
    Applies minimal preprocessing to maintain BERT compatibility.
    """
    
    def __init__(self):
        """Initialize lightweight preprocessor."""
        self.html_pattern = re.compile(r'<[^>]+>')
        self.url_pattern = re.compile(r'http\S+|www\.\S+')
        self.whitespace_pattern = re.compile(r'\s+')
    
    def preprocess(self, text: str) -> str:
        """
        Apply light preprocessing suitable for transformer models.
        
        Args:
            text: Input text
            
        Returns:
            Lightly preprocessed text
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Remove HTML
        text = self.html_pattern.sub(' ', text)
        
        # Remove URLs
        text = self.url_pattern.sub(' ', text)
        
        # Normalize whitespace
        text = self.whitespace_pattern.sub(' ', text).strip()
        
        return text


def create_preprocessor(config_dict: Optional[dict] = None) -> TextPreprocessor:
    """
    Factory function to create a preprocessor with custom config.
    
    Args:
        config_dict: Dictionary of configuration options
        
    Returns:
        Configured TextPreprocessor instance
    """
    if config_dict:
        config = PreprocessorConfig(**config_dict)
    else:
        config = PreprocessorConfig()
    
    return TextPreprocessor(config)


# Convenience instance
default_preprocessor = TextPreprocessor()
light_preprocessor = LightPreprocessor()


def preprocess_text(text: str, **kwargs) -> str:
    """
    Convenience function to preprocess a single text.
    
    Args:
        text: Input text
        **kwargs: Preprocessing options
        
    Returns:
        Preprocessed text
    """
    if kwargs:
        preprocessor = create_preprocessor(kwargs)
    else:
        preprocessor = default_preprocessor
    
    return preprocessor.preprocess(text)


if __name__ == "__main__":
    # Example usage and testing
    sample_texts = [
        "BREAKING NEWS!!! Check out this amazing article at https://example.com 😱😱😱",
        "<p>This is <b>HTML</b> content</p> with tags!!!",
        "I don't think this is real... it's sooooo fake!!!",
        "Contact us at test@email.com for more information.",
    ]
    
    preprocessor = TextPreprocessor()
    
    print("=" * 60)
    print("Text Preprocessing Examples")
    print("=" * 60)
    
    for text in sample_texts:
        print(f"\nOriginal: {text}")
        print(f"Processed: {preprocessor.preprocess(text)}")
        print(f"Tokens: {preprocessor.preprocess(text, return_tokens=True)}")
        print("-" * 40)
