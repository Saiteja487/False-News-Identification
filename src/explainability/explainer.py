"""
Model Explainability Module for Fake News Detection.
Implements SHAP and LIME for explaining model predictions.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union, Callable
from dataclasses import dataclass
import logging
from pathlib import Path
import re

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Check for optional dependencies
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not installed. Install with: pip install shap")

try:
    from lime.lime_text import LimeTextExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    logger.warning("LIME not installed. Install with: pip install lime")


@dataclass
class ExplanationResult:
    """Container for explanation results."""
    
    text: str
    prediction: int
    prediction_label: str
    confidence: float
    important_words: List[Tuple[str, float]]
    explanation_type: str
    raw_scores: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'text': self.text,
            'prediction': self.prediction,
            'prediction_label': self.prediction_label,
            'confidence': self.confidence,
            'important_words': [
                {'word': word, 'score': score}
                for word, score in self.important_words
            ],
            'explanation_type': self.explanation_type
        }


class SHAPExplainer:
    """
    SHAP (SHapley Additive exPlanations) Explainer for text classification.
    
    Uses SHAP values to explain individual predictions by showing
    the contribution of each word to the prediction.
    """
    
    def __init__(
        self,
        predict_func: Callable,
        class_names: List[str] = ['REAL', 'FAKE'],
        max_samples: int = 100
    ):
        """
        Initialize SHAP explainer.
        
        Args:
            predict_func: Function that takes list of texts and returns probabilities
            class_names: Names of output classes
            max_samples: Maximum samples for background dataset
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP is not installed. Install with: pip install shap")
        
        self.predict_func = predict_func
        self.class_names = class_names
        self.max_samples = max_samples
        self.explainer = None
        self.background_data = None
        
        logger.info("SHAPExplainer initialized")
    
    def fit(self, background_texts: List[str]) -> 'SHAPExplainer':
        """
        Fit the explainer with background data.
        
        Args:
            background_texts: Sample texts for computing SHAP values
            
        Returns:
            Self for chaining
        """
        # Sample background data if too large
        if len(background_texts) > self.max_samples:
            indices = np.random.choice(
                len(background_texts), self.max_samples, replace=False
            )
            background_texts = [background_texts[i] for i in indices]
        
        self.background_data = background_texts
        
        # Create masker for text
        masker = shap.maskers.Text(tokenizer=r"\W+")
        
        # Create explainer
        self.explainer = shap.Explainer(
            self.predict_func,
            masker=masker,
            output_names=self.class_names
        )
        
        logger.info(f"SHAP explainer fitted with {len(background_texts)} samples")
        return self
    
    def explain(
        self,
        text: str,
        top_n: int = 20
    ) -> ExplanationResult:
        """
        Explain a single prediction.
        
        Args:
            text: Text to explain
            top_n: Number of top features to return
            
        Returns:
            ExplanationResult with word contributions
        """
        if self.explainer is None:
            raise ValueError("Explainer not fitted. Call fit() first.")
        
        # Get prediction
        probs = self.predict_func([text])[0]
        prediction = int(np.argmax(probs))
        confidence = float(probs[prediction])
        
        # Compute SHAP values
        shap_values = self.explainer([text])
        
        # Get word contributions for the predicted class
        values = shap_values.values[0, :, prediction]
        tokens = shap_values.data[0]
        
        # Filter valid tokens
        word_scores = []
        for token, score in zip(tokens, values):
            if token.strip() and not token.isspace():
                word_scores.append((token, float(score)))
        
        # Sort by absolute score and get top N
        word_scores.sort(key=lambda x: abs(x[1]), reverse=True)
        important_words = word_scores[:top_n]
        
        return ExplanationResult(
            text=text,
            prediction=prediction,
            prediction_label=self.class_names[prediction],
            confidence=confidence,
            important_words=important_words,
            explanation_type='SHAP',
            raw_scores={'shap_values': values.tolist(), 'tokens': tokens}
        )
    
    def explain_batch(
        self,
        texts: List[str],
        top_n: int = 20
    ) -> List[ExplanationResult]:
        """
        Explain multiple predictions.
        
        Args:
            texts: List of texts to explain
            top_n: Number of top features per text
            
        Returns:
            List of ExplanationResult objects
        """
        return [self.explain(text, top_n) for text in texts]


class LIMEExplainer:
    """
    LIME (Local Interpretable Model-agnostic Explanations) Explainer.
    
    Explains predictions by training local linear models around
    individual predictions.
    """
    
    def __init__(
        self,
        predict_func: Callable,
        class_names: List[str] = ['REAL', 'FAKE'],
        num_features: int = 20,
        num_samples: int = 5000
    ):
        """
        Initialize LIME explainer.
        
        Args:
            predict_func: Function that takes list of texts and returns probabilities
            class_names: Names of output classes
            num_features: Number of features in explanation
            num_samples: Number of samples for local model
        """
        if not LIME_AVAILABLE:
            raise ImportError("LIME is not installed. Install with: pip install lime")
        
        self.predict_func = predict_func
        self.class_names = class_names
        self.num_features = num_features
        self.num_samples = num_samples
        
        self.explainer = LimeTextExplainer(class_names=class_names)
        
        logger.info("LIMEExplainer initialized")
    
    def explain(
        self,
        text: str,
        top_n: Optional[int] = None
    ) -> ExplanationResult:
        """
        Explain a single prediction.
        
        Args:
            text: Text to explain
            top_n: Number of top features (uses num_features if None)
            
        Returns:
            ExplanationResult with word contributions
        """
        if top_n is None:
            top_n = self.num_features
        
        # Get prediction
        probs = self.predict_func([text])[0]
        prediction = int(np.argmax(probs))
        confidence = float(probs[prediction])
        
        # Generate explanation
        explanation = self.explainer.explain_instance(
            text,
            self.predict_func,
            num_features=top_n,
            num_samples=self.num_samples,
            labels=[prediction]
        )
        
        # Extract word contributions
        word_scores = explanation.as_list(label=prediction)
        important_words = [(word, float(score)) for word, score in word_scores]
        
        return ExplanationResult(
            text=text,
            prediction=prediction,
            prediction_label=self.class_names[prediction],
            confidence=confidence,
            important_words=important_words,
            explanation_type='LIME',
            raw_scores={
                'local_exp': explanation.local_exp[prediction],
                'intercept': explanation.intercept[prediction]
            }
        )
    
    def explain_batch(
        self,
        texts: List[str],
        top_n: Optional[int] = None
    ) -> List[ExplanationResult]:
        """
        Explain multiple predictions.
        
        Args:
            texts: List of texts to explain
            top_n: Number of top features per text
            
        Returns:
            List of ExplanationResult objects
        """
        return [self.explain(text, top_n) for text in texts]


class SimpleWordImportance:
    """
    Simple word importance explainer using TF-IDF weights.
    
    Fallback explainer that doesn't require SHAP or LIME.
    Uses TF-IDF weights and model coefficients when available.
    """
    
    def __init__(
        self,
        predict_func: Callable,
        vectorizer=None,
        model=None,
        class_names: List[str] = ['REAL', 'FAKE']
    ):
        """
        Initialize simple explainer.
        
        Args:
            predict_func: Prediction function
            vectorizer: TF-IDF vectorizer (optional)
            model: Model with coef_ attribute (optional)
            class_names: Class names
        """
        self.predict_func = predict_func
        self.vectorizer = vectorizer
        self.model = model
        self.class_names = class_names
        
        logger.info("SimpleWordImportance explainer initialized")
    
    def _get_word_weights(self, text: str) -> Dict[str, float]:
        """Get word weights from TF-IDF and model coefficients."""
        weights = {}
        
        if self.vectorizer is not None:
            # Get TF-IDF weights for the text
            tfidf_matrix = self.vectorizer.transform([text])
            feature_names = self.vectorizer.get_feature_names_out()
            
            # Get non-zero indices
            non_zero_idx = tfidf_matrix.nonzero()[1]
            
            for idx in non_zero_idx:
                word = feature_names[idx]
                tfidf_weight = tfidf_matrix[0, idx]
                
                # If model has coefficients, multiply
                if self.model is not None and hasattr(self.model, 'coef_'):
                    coef = self.model.coef_[0][idx]
                    weights[word] = float(tfidf_weight * coef)
                else:
                    weights[word] = float(tfidf_weight)
        
        return weights
    
    def explain(
        self,
        text: str,
        top_n: int = 20
    ) -> ExplanationResult:
        """
        Explain a prediction using word importance.
        
        Args:
            text: Text to explain
            top_n: Number of top features
            
        Returns:
            ExplanationResult
        """
        # Get prediction
        probs = self.predict_func([text])[0]
        prediction = int(np.argmax(probs))
        confidence = float(probs[prediction])
        
        # Get word weights
        if self.vectorizer is not None:
            word_weights = self._get_word_weights(text)
            
            # Sort by absolute weight
            sorted_words = sorted(
                word_weights.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            )[:top_n]
        else:
            # Simple word frequency based
            words = re.findall(r'\w+', text.lower())
            word_freq = {}
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
            
            sorted_words = sorted(
                word_freq.items(),
                key=lambda x: x[1],
                reverse=True
            )[:top_n]
        
        return ExplanationResult(
            text=text,
            prediction=prediction,
            prediction_label=self.class_names[prediction],
            confidence=confidence,
            important_words=sorted_words,
            explanation_type='WordImportance'
        )


class ModelExplainer:
    """
    Unified explainer interface.
    
    Automatically selects the best available explanation method.
    """
    
    def __init__(
        self,
        predict_func: Callable,
        class_names: List[str] = ['REAL', 'FAKE'],
        method: str = 'auto',
        vectorizer=None,
        model=None
    ):
        """
        Initialize model explainer.
        
        Args:
            predict_func: Prediction function
            class_names: Class names
            method: Explanation method ('shap', 'lime', 'simple', 'auto')
            vectorizer: TF-IDF vectorizer for simple method
            model: Model for simple method
        """
        self.predict_func = predict_func
        self.class_names = class_names
        self.method = method
        self.explainer = None
        
        # Select explainer
        if method == 'auto':
            if LIME_AVAILABLE:
                self.method = 'lime'
            elif SHAP_AVAILABLE:
                self.method = 'shap'
            else:
                self.method = 'simple'
        
        # Initialize explainer
        if self.method == 'shap' and SHAP_AVAILABLE:
            self.explainer = SHAPExplainer(predict_func, class_names)
        elif self.method == 'lime' and LIME_AVAILABLE:
            self.explainer = LIMEExplainer(predict_func, class_names)
        else:
            self.explainer = SimpleWordImportance(
                predict_func, vectorizer, model, class_names
            )
        
        logger.info(f"ModelExplainer initialized with method: {self.method}")
    
    def fit(self, background_texts: Optional[List[str]] = None) -> 'ModelExplainer':
        """
        Fit explainer (only needed for SHAP).
        
        Args:
            background_texts: Background data for SHAP
            
        Returns:
            Self for chaining
        """
        if isinstance(self.explainer, SHAPExplainer) and background_texts:
            self.explainer.fit(background_texts)
        return self
    
    def explain(
        self,
        text: str,
        top_n: int = 20
    ) -> ExplanationResult:
        """
        Explain a prediction.
        
        Args:
            text: Text to explain
            top_n: Number of top features
            
        Returns:
            ExplanationResult
        """
        return self.explainer.explain(text, top_n)
    
    def explain_batch(
        self,
        texts: List[str],
        top_n: int = 20
    ) -> List[ExplanationResult]:
        """
        Explain multiple predictions.
        
        Args:
            texts: Texts to explain
            top_n: Number of top features per text
            
        Returns:
            List of ExplanationResult objects
        """
        return [self.explain(text, top_n) for text in texts]
    
    def highlight_text(
        self,
        text: str,
        top_n: int = 10
    ) -> Dict[str, Any]:
        """
        Get highlighted text with word importance scores.
        
        Args:
            text: Text to highlight
            top_n: Number of words to highlight
            
        Returns:
            Dictionary with highlighted words and scores
        """
        result = self.explain(text, top_n)
        
        # Create word to score mapping
        word_scores = {word.lower(): score for word, score in result.important_words}
        
        # Split text into words
        words = re.findall(r'\w+|\W+', text)
        
        # Create highlighted output
        highlighted = []
        for word in words:
            if word.lower() in word_scores:
                score = word_scores[word.lower()]
                # Determine color based on score and prediction
                if result.prediction == 1:  # FAKE
                    color = 'red' if score > 0 else 'green'
                else:  # REAL
                    color = 'green' if score > 0 else 'red'
                
                highlighted.append({
                    'word': word,
                    'score': score,
                    'color': color,
                    'is_highlighted': True
                })
            else:
                highlighted.append({
                    'word': word,
                    'score': 0,
                    'color': None,
                    'is_highlighted': False
                })
        
        return {
            'prediction': result.prediction,
            'prediction_label': result.prediction_label,
            'confidence': result.confidence,
            'highlighted_words': highlighted,
            'top_words': result.important_words
        }


def create_explainer(
    predict_func: Callable,
    method: str = 'auto',
    **kwargs
) -> ModelExplainer:
    """
    Factory function to create explainer.
    
    Args:
        predict_func: Prediction function
        method: Explanation method
        **kwargs: Additional arguments
        
    Returns:
        ModelExplainer instance
    """
    return ModelExplainer(predict_func, method=method, **kwargs)


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("Model Explainability Demo")
    print("=" * 60)
    
    # Mock prediction function for demo
    def mock_predict(texts):
        """Mock prediction function."""
        probs = []
        for text in texts:
            # Simple rule-based mock
            fake_score = 0.3
            if any(word in text.lower() for word in ['breaking', 'shocking', 'unbelievable']):
                fake_score += 0.4
            if text.count('!') > 2:
                fake_score += 0.2
            fake_score = min(0.95, max(0.05, fake_score))
            probs.append([1 - fake_score, fake_score])
        return np.array(probs)
    
    # Test texts
    test_texts = [
        "BREAKING NEWS!!! Shocking discovery changes everything!!!",
        "Scientists publish research findings in peer-reviewed journal."
    ]
    
    print("\nAvailable methods:")
    print(f"  SHAP: {SHAP_AVAILABLE}")
    print(f"  LIME: {LIME_AVAILABLE}")
    
    # Create explainer
    explainer = create_explainer(mock_predict, method='auto')
    
    for text in test_texts:
        print(f"\nText: {text[:50]}...")
        result = explainer.explain(text)
        print(f"Prediction: {result.prediction_label} ({result.confidence:.2%})")
        print(f"Top contributing words:")
        for word, score in result.important_words[:5]:
            print(f"  - {word}: {score:.4f}")
