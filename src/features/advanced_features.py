"""
Readability & URL Feature Extractors for Fake News Detection.

Readability metrics measure how difficult text is to read. Fake news
tends to have lower readability scores (simpler language targeting
broader audiences) compared to legitimate journalism.

URL features capture structural patterns in article URLs that correlate
with fake news domains (e.g., unusual TLD, excessive hyphens, HTTP only).

POS tagging frequency captures the distribution of parts-of-speech,
revealing differences in writing style between fake and real news.
"""

import numpy as np
import re
from typing import Dict, List, Optional, Any
from collections import Counter
import logging

import nltk
from nltk.tokenize import word_tokenize, sent_tokenize

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Ensure NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger', quiet=True)

# Optional: textstat for readability
try:
    import textstat
    TEXTSTAT_AVAILABLE = True
except ImportError:
    TEXTSTAT_AVAILABLE = False
    logger.warning("textstat not installed. Readability features will use built-in estimation.")

# Optional: tldextract for URL parsing
try:
    import tldextract
    TLDEXTRACT_AVAILABLE = True
except ImportError:
    TLDEXTRACT_AVAILABLE = False
    logger.warning("tldextract not installed. URL features will use regex-based extraction.")


class ReadabilityExtractor:
    """
    Extracts readability metrics from text.
    
    Metrics implemented:
    - ARI (Automated Readability Index)
    - Flesch-Kincaid Grade Level
    - Flesch Reading Ease
    - Gunning Fog Index
    - SMOG Index
    - Coleman-Liau Index
    
    Each metric estimates the US grade level needed to understand the text.
    """
    
    FEATURE_NAMES = [
        'ari', 'flesch_kincaid_grade', 'flesch_reading_ease',
        'gunning_fog', 'smog_index', 'coleman_liau',
        'avg_syllables_per_word', 'avg_words_per_sentence',
        'num_sentences', 'num_words', 'num_chars',
        'num_syllables', 'num_complex_words'
    ]
    
    def __init__(self, use_textstat: bool = True):
        """
        Args:
            use_textstat: Use textstat library if available (more accurate).
        """
        self.use_textstat = use_textstat and TEXTSTAT_AVAILABLE
    
    @staticmethod
    def _count_syllables(word: str) -> int:
        """
        Estimate syllable count using vowel-group heuristic.
        
        Rule: Count vowel groups, subtract silent-e, ensure minimum 1.
        """
        word = word.lower().strip()
        if not word:
            return 0
        
        vowels = 'aeiouy'
        count = 0
        prev_vowel = False
        
        for char in word:
            if char in vowels:
                if not prev_vowel:
                    count += 1
                prev_vowel = True
            else:
                prev_vowel = False
        
        # Silent e
        if word.endswith('e') and count > 1:
            count -= 1
        
        return max(count, 1)
    
    def _basic_stats(self, text: str) -> Dict[str, float]:
        """Compute basic text statistics needed by all formulas."""
        sentences = sent_tokenize(text) if text else ['']
        words = word_tokenize(text) if text else []
        words = [w for w in words if w.isalpha()]
        
        n_sentences = max(len(sentences), 1)
        n_words = max(len(words), 1)
        n_chars = sum(len(w) for w in words)
        
        syllables = [self._count_syllables(w) for w in words]
        n_syllables = sum(syllables)
        n_complex = sum(1 for s in syllables if s >= 3)
        
        return {
            'n_sentences': n_sentences,
            'n_words': n_words,
            'n_chars': n_chars,
            'n_syllables': n_syllables,
            'n_complex': n_complex,
            'avg_word_len': n_chars / n_words,
            'avg_sentence_len': n_words / n_sentences,
            'avg_syllables': n_syllables / n_words
        }
    
    def extract_features(self, text: str) -> Dict[str, float]:
        """Extract all readability features from text."""
        if not text or not isinstance(text, str) or len(text.strip()) < 10:
            return {name: 0.0 for name in self.FEATURE_NAMES}
        
        if self.use_textstat:
            return self._extract_with_textstat(text)
        else:
            return self._extract_manual(text)
    
    def _extract_with_textstat(self, text: str) -> Dict[str, float]:
        """Extract using textstat library."""
        stats = self._basic_stats(text)
        
        try:
            ari = textstat.automated_readability_index(text)
        except Exception:
            ari = 0.0
        
        try:
            fk_grade = textstat.flesch_kincaid_grade(text)
        except Exception:
            fk_grade = 0.0
        
        try:
            fre = textstat.flesch_reading_ease(text)
        except Exception:
            fre = 0.0
        
        try:
            gf = textstat.gunning_fog(text)
        except Exception:
            gf = 0.0
        
        try:
            smog = textstat.smog_index(text)
        except Exception:
            smog = 0.0
        
        try:
            cl = textstat.coleman_liau_index(text)
        except Exception:
            cl = 0.0
        
        return {
            'ari': float(ari),
            'flesch_kincaid_grade': float(fk_grade),
            'flesch_reading_ease': float(fre),
            'gunning_fog': float(gf),
            'smog_index': float(smog),
            'coleman_liau': float(cl),
            'avg_syllables_per_word': stats['avg_syllables'],
            'avg_words_per_sentence': stats['avg_sentence_len'],
            'num_sentences': stats['n_sentences'],
            'num_words': stats['n_words'],
            'num_chars': stats['n_chars'],
            'num_syllables': stats['n_syllables'],
            'num_complex_words': stats['n_complex']
        }
    
    def _extract_manual(self, text: str) -> Dict[str, float]:
        """Manual computation of readability formulas."""
        s = self._basic_stats(text)
        
        w, sn, c, sy, cx = s['n_words'], s['n_sentences'], s['n_chars'], s['n_syllables'], s['n_complex']
        
        # ARI = 4.71 * (chars/words) + 0.5 * (words/sentences) - 21.43
        ari = 4.71 * (c / w) + 0.5 * (w / sn) - 21.43
        
        # Flesch-Kincaid = 0.39 * (words/sentences) + 11.8 * (syllables/words) - 15.59
        fk_grade = 0.39 * (w / sn) + 11.8 * (sy / w) - 15.59
        
        # Flesch Reading Ease = 206.835 - 1.015*(words/sentences) - 84.6*(syllables/words)
        fre = 206.835 - 1.015 * (w / sn) - 84.6 * (sy / w)
        
        # Gunning Fog = 0.4 * ((words/sentences) + 100*(complex/words))
        gf = 0.4 * ((w / sn) + 100.0 * (cx / w))
        
        # SMOG = 3 + sqrt(30 * complex_words / sentences) [requires >= 30 sentences ideally]
        smog = 3.0 + (30.0 * cx / sn) ** 0.5 if sn >= 3 else 0.0
        
        # Coleman-Liau = 0.0588*L - 0.296*S - 15.8  (L=avg letters per 100 words, S=avg sentences per 100 words)
        L = (c / w) * 100.0
        S = (sn / w) * 100.0
        cl = 0.0588 * L - 0.296 * S - 15.8
        
        return {
            'ari': float(ari),
            'flesch_kincaid_grade': float(fk_grade),
            'flesch_reading_ease': float(fre),
            'gunning_fog': float(gf),
            'smog_index': float(smog),
            'coleman_liau': float(cl),
            'avg_syllables_per_word': s['avg_syllables'],
            'avg_words_per_sentence': s['avg_sentence_len'],
            'num_sentences': float(s['n_sentences']),
            'num_words': float(s['n_words']),
            'num_chars': float(s['n_chars']),
            'num_syllables': float(s['n_syllables']),
            'num_complex_words': float(s['n_complex'])
        }
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """Extract readability features from multiple texts."""
        return np.array([list(self.extract_features(t).values()) for t in texts])
    
    def get_feature_names(self) -> List[str]:
        return self.FEATURE_NAMES


class URLFeatureExtractor:
    """
    Extract features from URLs embedded in news articles.
    
    Fake news domains often exhibit:
    - HTTP (not HTTPS)
    - Unusual TLDs (.info, .xyz, .click)
    - Excessive hyphens in domain (keyword-stuffed)
    - Very long URLs
    - Many path segments (deep linking to obscure pages)
    - Presence of email-like patterns
    """
    
    SUSPICIOUS_TLDS = {
        '.info', '.xyz', '.click', '.link', '.top', '.win', '.gdn',
        '.bid', '.stream', '.club', '.site', '.online', '.buzz',
        '.work', '.party', '.science', '.review', '.country',
        '.kim', '.cricket', '.racing', '.download', '.trade'
    }
    
    FEATURE_NAMES = [
        'has_url', 'url_count', 'avg_url_length', 'max_url_length',
        'https_ratio', 'has_http_only', 'avg_dots_per_url',
        'avg_hyphens_per_url', 'avg_slashes_per_url',
        'has_suspicious_tld', 'has_email', 'has_ip_address',
        'avg_path_depth', 'has_query_params'
    ]
    
    URL_PATTERN = re.compile(
        r'https?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F]{2}))+',
        re.IGNORECASE
    )
    
    EMAIL_PATTERN = re.compile(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    )
    
    IP_PATTERN = re.compile(
        r'https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}'
    )
    
    def extract_features(self, text: str) -> Dict[str, float]:
        """Extract URL-based features from text."""
        if not text or not isinstance(text, str):
            return {name: 0.0 for name in self.FEATURE_NAMES}
        
        urls = self.URL_PATTERN.findall(text)
        emails = self.EMAIL_PATTERN.findall(text)
        ip_urls = self.IP_PATTERN.findall(text)
        
        n_urls = len(urls)
        
        if n_urls == 0:
            features = {name: 0.0 for name in self.FEATURE_NAMES}
            features['has_email'] = 1.0 if emails else 0.0
            return features
        
        url_lengths = [len(u) for u in urls]
        https_count = sum(1 for u in urls if u.startswith('https'))
        
        dots = [u.count('.') for u in urls]
        hyphens = [u.count('-') for u in urls]
        slashes = [u.count('/') - 2 for u in urls]  # Subtract protocol slashes
        
        # Check TLDs
        suspicious_tld = False
        for url in urls:
            for tld in self.SUSPICIOUS_TLDS:
                if tld in url.lower():
                    suspicious_tld = True
                    break
        
        # Path depth
        path_depths = []
        for url in urls:
            parts = url.split('/')
            path_depths.append(max(len(parts) - 3, 0))  # Subtract proto + domain
        
        # Query params
        has_query = any('?' in u for u in urls)
        
        return {
            'has_url': 1.0,
            'url_count': float(n_urls),
            'avg_url_length': float(np.mean(url_lengths)),
            'max_url_length': float(max(url_lengths)),
            'https_ratio': float(https_count / n_urls),
            'has_http_only': 1.0 if https_count == 0 else 0.0,
            'avg_dots_per_url': float(np.mean(dots)),
            'avg_hyphens_per_url': float(np.mean(hyphens)),
            'avg_slashes_per_url': float(np.mean(slashes)),
            'has_suspicious_tld': 1.0 if suspicious_tld else 0.0,
            'has_email': 1.0 if emails else 0.0,
            'has_ip_address': 1.0 if ip_urls else 0.0,
            'avg_path_depth': float(np.mean(path_depths)),
            'has_query_params': 1.0 if has_query else 0.0
        }
    
    def transform(self, texts: List[str]) -> np.ndarray:
        return np.array([list(self.extract_features(t).values()) for t in texts])
    
    def get_feature_names(self) -> List[str]:
        return self.FEATURE_NAMES


class POSTagExtractor:
    """
    Part-of-Speech tagging frequency distribution extractor.
    
    Fake news tends to differ in POS distribution:
    - More adjectives/adverbs (sensational language)
    - Fewer proper nouns (fewer real names/places cited)
    - More pronouns (vague attribution: "they", "someone")
    - Fewer determiners (simplified grammar)
    """
    
    POS_CATEGORIES = [
        'NN', 'NNS', 'NNP', 'NNPS',       # Nouns
        'VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ',  # Verbs
        'JJ', 'JJR', 'JJS',                # Adjectives
        'RB', 'RBR', 'RBS',                # Adverbs
        'PRP', 'PRP$', 'WP', 'WP$',        # Pronouns
        'DT', 'IN', 'CC', 'MD',            # Others
        'CD', 'EX', 'FW', 'UH'             # Numbers, existential, foreign, interjection
    ]
    
    def __init__(self):
        self.feature_names = [f'pos_{tag.lower()}' for tag in self.POS_CATEGORIES] + [
            'pos_noun_ratio', 'pos_verb_ratio', 'pos_adj_ratio',
            'pos_adv_ratio', 'pos_pronoun_ratio', 'pos_proper_noun_ratio'
        ]
    
    def extract_features(self, text: str) -> Dict[str, float]:
        """Extract POS tag frequency distribution."""
        if not text or len(text.strip()) < 5:
            return {name: 0.0 for name in self.feature_names}
        
        try:
            tokens = word_tokenize(text)
            tagged = nltk.pos_tag(tokens)
        except Exception:
            return {name: 0.0 for name in self.feature_names}
        
        n_tokens = max(len(tagged), 1)
        tag_counts = Counter(tag for _, tag in tagged)
        
        features = {}
        for tag in self.POS_CATEGORIES:
            features[f'pos_{tag.lower()}'] = tag_counts.get(tag, 0) / n_tokens
        
        # Aggregate ratios
        noun_tags = ['NN', 'NNS', 'NNP', 'NNPS']
        verb_tags = ['VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ']
        adj_tags = ['JJ', 'JJR', 'JJS']
        adv_tags = ['RB', 'RBR', 'RBS']
        pron_tags = ['PRP', 'PRP$', 'WP', 'WP$']
        proper_tags = ['NNP', 'NNPS']
        
        features['pos_noun_ratio'] = sum(tag_counts.get(t, 0) for t in noun_tags) / n_tokens
        features['pos_verb_ratio'] = sum(tag_counts.get(t, 0) for t in verb_tags) / n_tokens
        features['pos_adj_ratio'] = sum(tag_counts.get(t, 0) for t in adj_tags) / n_tokens
        features['pos_adv_ratio'] = sum(tag_counts.get(t, 0) for t in adv_tags) / n_tokens
        features['pos_pronoun_ratio'] = sum(tag_counts.get(t, 0) for t in pron_tags) / n_tokens
        features['pos_proper_noun_ratio'] = sum(tag_counts.get(t, 0) for t in proper_tags) / n_tokens
        
        return features
    
    def transform(self, texts: List[str]) -> np.ndarray:
        return np.array([list(self.extract_features(t).values()) for t in texts])
    
    def get_feature_names(self) -> List[str]:
        return self.feature_names


class MisspellingDetector:
    """
    Misspelled word ratio detector.
    
    Fake news articles frequently contain more spelling errors than
    professionally edited legitimate news.
    """
    
    def __init__(self):
        try:
            from spellchecker import SpellChecker
            self.spell = SpellChecker()
            self.available = True
        except ImportError:
            self.available = False
            logger.warning("pyspellchecker not installed. Misspelling features disabled.")
    
    def extract_features(self, text: str) -> Dict[str, float]:
        """Compute misspelling ratio."""
        if not self.available or not text:
            return {'misspelled_ratio': 0.0, 'misspelled_count': 0.0}
        
        words = re.findall(r'\b[a-zA-Z]{2,}\b', text.lower())
        if not words:
            return {'misspelled_ratio': 0.0, 'misspelled_count': 0.0}
        
        misspelled = self.spell.unknown(words)
        ratio = len(misspelled) / len(words)
        
        return {
            'misspelled_ratio': float(ratio),
            'misspelled_count': float(len(misspelled))
        }
    
    def transform(self, texts: List[str]) -> np.ndarray:
        return np.array([list(self.extract_features(t).values()) for t in texts])
    
    def get_feature_names(self) -> List[str]:
        return ['misspelled_ratio', 'misspelled_count']


class ComprehensiveFeatureExtractor:
    """
    Combines ALL specified feature types into a single feature matrix:
    
    1. TF-IDF (Bag of Words replacement — top-N weighted terms)
    2. URL features (length, protocol, dots, hyphens, slashes, email)
    3. Readability metrics (ARI, FK, FRE, GF, SMOG, CL)
    4. POS tagging frequency distribution
    5. Misspelled word ratio
    6. Stylometric features (from existing StyleFeatureExtractor)
    """
    
    def __init__(self):
        self.readability = ReadabilityExtractor()
        self.url_extractor = URLFeatureExtractor()
        self.pos_extractor = POSTagExtractor()
        self.misspelling = MisspellingDetector()
        
        self._all_feature_names = (
            self.readability.get_feature_names() +
            self.url_extractor.get_feature_names() +
            self.pos_extractor.get_feature_names() +
            self.misspelling.get_feature_names()
        )
    
    def extract_all(self, text: str) -> Dict[str, float]:
        """Extract all non-TF-IDF features from a single text."""
        features = {}
        features.update(self.readability.extract_features(text))
        features.update(self.url_extractor.extract_features(text))
        features.update(self.pos_extractor.extract_features(text))
        features.update(self.misspelling.extract_features(text))
        return features
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """Extract all supplementary features from texts."""
        return np.array([list(self.extract_all(t).values()) for t in texts])
    
    def get_feature_names(self) -> List[str]:
        return self._all_feature_names
