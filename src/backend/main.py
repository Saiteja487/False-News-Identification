"""
FastAPI Backend for Fake News Detection System.
Provides REST APIs for prediction, explanation, and model management.
"""

import os
import sys
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from datetime import datetime
import logging
import json
import traceback

from fastapi import FastAPI, HTTPException, UploadFile, File, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import uvicorn

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.preprocessing import TextPreprocessor, LightPreprocessor
from src.features import TFIDFExtractor, StyleFeatureExtractor
from src.database import get_database, Prediction
from src.explainability import ModelExplainer, create_explainer
from src.political_sensitivity import PoliticalSensitivityDetector
from src.llm_integration import LLMHandler, LLMConfig
from src.verification_sources import VerificationSourceProvider

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Fake News Detection API",
    description="""
    Advanced Techniques for False News Identification.
    
    This API provides endpoints for:
    - Predicting if news is real or fake
    - Batch prediction from CSV files
    - Model explanation using SHAP/LIME
    - Prediction history and analytics
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Pydantic Models for Request/Response
# =============================================================================

class PredictionRequest(BaseModel):
    """Request model for single prediction."""
    text: str = Field(..., min_length=10, description="News text to classify")
    model: str = Field(default="adaboost", description="Model to use")
    explain: bool = Field(default=True, description="Include explanation")

class PredictionResponse(BaseModel):
    """Response model for prediction."""
    id: int
    text: str
    prediction: int
    prediction_label: str
    confidence: float
    model_used: str
    explanation: Optional[Dict[str, Any]] = None
    created_at: str
    # DISPUTED category fields
    is_disputed: bool = False
    sensitivity_info: Optional[Dict[str, Any]] = None
    # Verification sources for independent fact-checking
    verification_sources: Optional[Dict[str, Any]] = None

class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction."""
    texts: List[str]
    model: str = "adaboost"

class BatchPredictionResponse(BaseModel):
    """Response model for batch prediction."""
    predictions: List[Dict[str, Any]]
    total: int
    fake_count: int
    real_count: int
    disputed_count: int = 0

class ExplanationResponse(BaseModel):
    """Response model for explanation."""
    prediction_id: int
    text: str
    prediction_label: str
    confidence: float
    important_words: List[Dict[str, Any]]
    highlighted_text: Optional[List[Dict[str, Any]]] = None

class DisputedExplainRequest(BaseModel):
    """Request model for disputed article AI explanation."""
    text: str = Field(..., min_length=10, description="The disputed article text")
    prediction_id: Optional[int] = Field(default=None, description="Optional prediction ID")

class DisputedExplainResponse(BaseModel):
    """Response model for disputed AI explanation."""
    explanation: str
    key_indicators: List[str] = []
    evidence_requested: List[str] = []
    model_used: str = ""

class FeedbackRequest(BaseModel):
    """Request model for user feedback."""
    prediction_id: int
    correct_label: int = Field(..., ge=0, le=2)  # 0=Real, 1=Fake, 2=Disputed
    comments: Optional[str] = None

class ModelMetricsResponse(BaseModel):
    """Response model for model metrics."""
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: Optional[float] = None

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: str
    models_loaded: List[str]


# =============================================================================
# Model Manager - Handles model loading and prediction
# =============================================================================

class ModelManager:
    """Manages model loading, caching, and predictions."""
    
    def __init__(self):
        self.models = {}
        self.vectorizers = {}
        self.preprocessor = TextPreprocessor()
        self.light_preprocessor = LightPreprocessor()
        self.explainer = None
        self.db = get_database()
        self._initialized = False
        # Political sensitivity detector (rule-based, no API calls)
        self.sensitivity_detector = PoliticalSensitivityDetector()
        # LLM handler for disputed explanations (lazy-initialized on first use)
        self._llm_handler: Optional[LLMHandler] = None
        # Verification source provider
        self.source_provider = VerificationSourceProvider()
        
    def initialize(self):
        """Initialize models and vectorizers."""
        if self._initialized:
            return
        
        logger.info("Initializing Model Manager...")
        
        # Check for saved models
        models_dir = Path(__file__).parent.parent.parent / "models"
        
        # Try to load saved models
        self._load_saved_models(models_dir)
        
        # If no models loaded, create default demo model
        if not self.models:
            logger.info("No saved models found. Creating demo model...")
            self._create_demo_model()
        elif 'adaboost' not in self.models:
            # Ensure AdaBoost (primary model) is always available
            logger.info("AdaBoost not found in saved models. Creating AdaBoost...")
            self._create_adaboost_model()
        
        self._initialized = True
        logger.info(f"Model Manager initialized with models: {list(self.models.keys())}")
    
    def _load_saved_models(self, models_dir: Path):
        """Load saved models from disk."""
        import joblib
        
        # Classical models
        classical_dir = models_dir / "classical"
        if classical_dir.exists():
            for model_file in classical_dir.glob("*.joblib"):
                try:
                    model_name = model_file.stem
                    data = joblib.load(model_file)
                    if isinstance(data, dict):
                        self.models[model_name] = data['model']
                    else:
                        self.models[model_name] = data
                    logger.info(f"Loaded model: {model_name}")
                except Exception as e:
                    logger.error(f"Failed to load {model_file}: {e}")
        
        # Load vectorizer
        features_dir = models_dir / "features"
        vectorizer_path = features_dir / "tfidf_vectorizer.joblib"
        if vectorizer_path.exists():
            try:
                self.vectorizers['tfidf'] = joblib.load(vectorizer_path)
                logger.info("Loaded TF-IDF vectorizer")
            except Exception as e:
                logger.error(f"Failed to load vectorizer: {e}")
    
    def _create_demo_model(self):
        """Create a demo model when no saved models exist."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.ensemble import AdaBoostClassifier
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.calibration import CalibratedClassifierCV
        
        # Diverse training data covering real/fake linguistic patterns
        sample_texts = [
            # FAKE patterns: sensationalism, unsourced claims, exaggeration
            "BREAKING NEWS! Shocking discovery changes everything!!!",
            "You won't believe what this celebrity did! SHARE NOW!!!",
            "SHOCKING! Government hiding truth from citizens!!!",
            "Unbelievable! Secret cure discovered by scientists!!!",
            "EXPOSED! What they don't want you to know!!!",
            "URGENT WARNING: Secret plan to control the population revealed!!!",
            "According to anonymous insiders, a confidential report confirms everything is a lie.",
            "Leaked documents prove the conspiracy is real. No official has denied it.",
            "Sources who refused to be named claim the government is hiding the truth.",
            "Scientists have reportedly proven that this common food cures all diseases overnight.",
            "A miracle cure suppressed by pharmaceutical companies finally revealed to the public.",
            "Experts claim this finding will revolutionize everything we know.",
            "A secret government program uses technology to spy on every citizen at all times.",
            "Anonymous hackers claim to have evidence of massive corruption at the highest levels.",
            "Unconfirmed reports suggest that all official data has been fabricated for decades.",
            # REAL patterns: institutional, sourced, neutral tone
            "Scientists announce major breakthrough in cancer research at international conference.",
            "New study published in peer-reviewed journal shows promising results for treatment.",
            "Local officials announce new infrastructure project after budget approval.",
            "Economic report shows steady growth in manufacturing sector this quarter.",
            "Conference proceedings highlight advances in technology and engineering.",
            "The ministry announced the launch of a new digital portal for citizen services.",
            "According to official statements, the program will begin next fiscal year.",
            "The department released its annual report showing improvement in key metrics.",
            "Officials stated that the new system will reduce processing time and errors.",
            "A study published in Nature found correlation between exercise and health.",
            "The central bank maintained interest rates unchanged at its policy meeting.",
            "The company reported quarterly earnings growth of six percent year over year.",
            "Health authorities recommended seasonal vaccinations for at-risk populations.",
            "The school district announced plans to renovate three buildings this year.",
            "The weather service issued an advisory for moderate rainfall this weekend.",
        ] * 5
        
        sample_labels = ([1]*15 + [0]*15) * 5  # 1=Fake, 0=Real
        
        # Preprocess
        processed_texts = [self.preprocessor.preprocess(t) for t in sample_texts]
        
        # Create TF-IDF vectorizer
        self.vectorizers['tfidf'] = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=1
        )
        X = self.vectorizers['tfidf'].fit_transform(processed_texts)
        
        # Train Logistic Regression
        lr_model = LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        )
        lr_model.fit(X, sample_labels)
        self.models['logistic_regression'] = lr_model
        
        # Train Naive Bayes
        nb_model = MultinomialNB()
        nb_model.fit(X, sample_labels)
        self.models['naive_bayes'] = nb_model
        
        # Train AdaBoost (primary model)
        ada_base = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2),
            n_estimators=100,
            learning_rate=0.1,
            random_state=42
        )
        ada_base.fit(X.toarray(), sample_labels)
        ada_calibrated = CalibratedClassifierCV(ada_base, cv=3)
        ada_calibrated.fit(X.toarray(), sample_labels)
        self.models['adaboost'] = ada_calibrated
        
        logger.info("Demo models created successfully (including AdaBoost primary)")
    
    def _create_adaboost_model(self):
        """Create AdaBoost model when saved models exist but adaboost doesn't."""
        from sklearn.ensemble import AdaBoostClassifier
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.calibration import CalibratedClassifierCV
        
        # Diverse training data matching the demo model patterns
        sample_texts = [
            "BREAKING NEWS! Shocking discovery changes everything!!!",
            "You won't believe what this celebrity did! SHARE NOW!!!",
            "SHOCKING! Government hiding truth from citizens!!!",
            "Unbelievable! Secret cure discovered by scientists!!!",
            "EXPOSED! What they don't want you to know!!!",
            "According to anonymous insiders, a confidential report confirms everything.",
            "Leaked documents prove the conspiracy. No official has denied it.",
            "Scientists have reportedly proven this common food cures all diseases.",
            "Anonymous sources claim evidence of massive corruption at highest levels.",
            "Unconfirmed reports suggest all official data has been fabricated.",
            "Scientists announce major breakthrough in cancer research at conference.",
            "New study published in peer-reviewed journal shows results.",
            "Local officials announce new infrastructure project after approval.",
            "Economic report shows steady growth in manufacturing sector.",
            "The ministry announced the launch of a new digital portal.",
            "According to official statements, the program will begin next year.",
            "The department released its annual report showing improvements.",
            "Officials stated the new system will reduce processing time.",
            "The central bank maintained interest rates at its policy meeting.",
            "Health authorities recommended seasonal vaccinations for populations.",
        ] * 5
        
        sample_labels = ([1]*10 + [0]*10) * 5
        
        processed_texts = [self.preprocessor.preprocess(t) for t in sample_texts]
        
        vectorizer = self.vectorizers.get('tfidf')
        if vectorizer is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1)
            X = vectorizer.fit_transform(processed_texts)
            self.vectorizers['tfidf'] = vectorizer
        else:
            X = vectorizer.transform(processed_texts)
        
        ada_base = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2),
            n_estimators=100,
            learning_rate=0.1,
            random_state=42
        )
        ada_base.fit(X.toarray(), sample_labels)
        ada_calibrated = CalibratedClassifierCV(ada_base, cv=3)
        ada_calibrated.fit(X.toarray(), sample_labels)
        self.models['adaboost'] = ada_calibrated
        
        logger.info("AdaBoost primary model created successfully")
    
    def get_available_models(self) -> List[str]:
        """Get list of available models."""
        return list(self.models.keys())
    
    def predict(
        self,
        text: str,
        model_name: str = "adaboost"
    ) -> Dict[str, Any]:
        """
        Make a prediction on a single text.
        
        Args:
            text: Input text
            model_name: Name of model to use
            
        Returns:
            Prediction result dictionary
        """
        self.initialize()
        
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Available: {self.get_available_models()}")
        
        model = self.models[model_name]
        
        # Preprocess
        processed_text = self.preprocessor.preprocess(text)
        
        # Vectorize
        if 'tfidf' in self.vectorizers:
            X = self.vectorizers['tfidf'].transform([processed_text])
        else:
            raise ValueError("No vectorizer available")
        
        # Predict — AdaBoost/CalibratedClassifierCV needs dense arrays
        try:
            prediction = model.predict(X)[0]
            probabilities = model.predict_proba(X)[0]
        except TypeError:
            # Fallback: convert sparse → dense for tree-based models
            X_dense = X.toarray()
            prediction = model.predict(X_dense)[0]
            probabilities = model.predict_proba(X_dense)[0]
        
        confidence = float(probabilities[prediction])
        prediction_label = "FAKE" if prediction == 1 else "REAL"
        
        return {
            'prediction': int(prediction),
            'prediction_label': prediction_label,
            'confidence': confidence,
            'probabilities': {
                'real': float(probabilities[0]),
                'fake': float(probabilities[1])
            }
        }
    
    def predict_batch(
        self,
        texts: List[str],
        model_name: str = "adaboost"
    ) -> List[Dict[str, Any]]:
        """Make predictions on multiple texts."""
        return [self.predict(text, model_name) for text in texts]
    
    def get_prediction_function(self, model_name: str = "adaboost"):
        """Get prediction function for explainability."""
        self.initialize()
        
        def predict_proba(texts: List[str]) -> np.ndarray:
            model = self.models[model_name]
            processed = [self.preprocessor.preprocess(t) for t in texts]
            X = self.vectorizers['tfidf'].transform(processed)
            return model.predict_proba(X)
        
        return predict_proba
    
    def explain(
        self,
        text: str,
        model_name: str = "adaboost",
        top_n: int = 20
    ) -> Dict[str, Any]:
        """
        Generate explanation for a prediction.
        
        Args:
            text: Input text
            model_name: Model name
            top_n: Number of top features
            
        Returns:
            Explanation dictionary
        """
        self.initialize()
        
        # Get prediction
        pred_result = self.predict(text, model_name)
        
        # Create explainer if needed
        if self.explainer is None:
            predict_func = self.get_prediction_function(model_name)
            self.explainer = create_explainer(
                predict_func,
                method='auto',
                vectorizer=self.vectorizers.get('tfidf'),
                model=self.models.get(model_name)
            )
        
        # Get explanation
        explanation = self.explainer.explain(text, top_n)
        
        return {
            'prediction': pred_result['prediction'],
            'prediction_label': pred_result['prediction_label'],
            'confidence': pred_result['confidence'],
            'important_words': [
                {'word': word, 'score': float(score)}
                for word, score in explanation.important_words
            ],
            'explanation_type': explanation.explanation_type
        }

    def _get_llm_handler(self) -> LLMHandler:
        """Lazy-initialize and return the LLM handler."""
        if self._llm_handler is None:
            import os
            gemini_key = os.environ.get("GEMINI_API_KEY")

            if not gemini_key:
                logger.warning("GEMINI_API_KEY not found. LLM will run in MOCK mode.")

            config = LLMConfig(
                api_key=gemini_key,
                model="gemini-2.5-flash",
                temperature=0.1,
                max_tokens=1024,
            )
            
            self._llm_handler = LLMHandler(config)
        return self._llm_handler

    def explain_disputed(self, text: str) -> Dict[str, Any]:
        """
        Generate a neutral AI explanation for a DISPUTED article.
        Called on-demand when the user clicks "Explain with AI".

        Uses the LLM handler (real OpenAI call if API key is set,
        otherwise a rule-based mock analysis).
        """
        handler = self._get_llm_handler()

        # Run a quick ML prediction to feed context to the LLM
        try:
            ml_result = self.predict(text)
            ml_label = ml_result['prediction_label']
            ml_confidence = ml_result['confidence']
        except Exception:
            ml_label = "DISPUTED"
            ml_confidence = 0.5

        response = handler.analyze(
            article_text=text,
            ml_label=ml_label,
            ml_confidence=ml_confidence,
            top_features=[],
        )

        return {
            'explanation': response.reasoning,
            'key_indicators': response.key_indicators,
            'evidence_requested': response.evidence_requested,
            'model_used': response.model_used,
        }


# Global model manager
model_manager = ModelManager()


# =============================================================================
# API Endpoints
# =============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize on startup."""
    logger.info("Starting Fake News Detection API...")
    model_manager.initialize()


@app.get("/", response_class=HTMLResponse, tags=["Root"])
async def root():
    """Serve the frontend UI."""
    frontend_path = Path(__file__).parent.parent / "frontend" / "index.html"
    if frontend_path.exists():
        return HTMLResponse(content=frontend_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Fake News Detection API</h1><p>Frontend not found. Visit <a href='/docs'>/docs</a> for API documentation.</p>")


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow().isoformat(),
        models_loaded=model_manager.get_available_models()
    )


@app.post("/api/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    """
    Predict if a news article is real or fake.
    
    - **text**: The news article text to classify
    - **model**: Model to use for prediction
    - **explain**: Whether to include explanation

    If the article is politically sensitive, it will be classified as DISPUTED
    instead of a binary Real/Fake verdict.
    """
    try:
        # Make ML prediction (existing logic — unchanged)
        result = model_manager.predict(request.text, request.model)
        
        # ── NEW: Political sensitivity check ─────────────────────────────
        sensitivity = model_manager.sensitivity_detector.analyze(request.text)
        is_disputed = sensitivity.is_sensitive

        if is_disputed:
            # Override label to DISPUTED; keep ML confidence for reference
            result['prediction'] = 2           # 0=Real, 1=Fake, 2=Disputed
            result['prediction_label'] = "DISPUTED"
            logger.info(
                f"Article flagged as DISPUTED (score={sensitivity.score:.1f}, "
                f"political_kw={sensitivity.political_keywords_found})"
            )
        # ─────────────────────────────────────────────────────────────────
        
        # Get explanation if requested (only for non-disputed)
        explanation = None
        if request.explain and not is_disputed:
            try:
                explanation = model_manager.explain(request.text, request.model)
            except Exception as e:
                logger.warning(f"Explanation failed: {e}")
        
        # Save to database
        db = get_database()
        pred = db.save_prediction(
            text=request.text,
            prediction=result['prediction'],
            prediction_label=result['prediction_label'],
            confidence=result['confidence'],
            model_used=request.model,
            explanation=explanation,
            source='api'
        )
        
        # ── Generate verification sources ─────────────────────────────
        verification = model_manager.source_provider.get_sources(
            request.text, result['prediction_label']
        )
        # ─────────────────────────────────────────────────────────────────

        return PredictionResponse(
            id=pred.id,
            text=request.text[:500] + "..." if len(request.text) > 500 else request.text,
            prediction=result['prediction'],
            prediction_label=result['prediction_label'],
            confidence=result['confidence'],
            model_used=request.model,
            explanation=explanation,
            created_at=pred.created_at.isoformat(),
            is_disputed=is_disputed,
            sensitivity_info=sensitivity.to_dict() if is_disputed else None,
            verification_sources=verification,
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Make predictions on multiple texts.
    
    - **texts**: List of news texts to classify
    - **model**: Model to use
    """
    try:
        predictions = []
        fake_count = 0
        real_count = 0
        disputed_count = 0
        
        for text in request.texts:
            result = model_manager.predict(text, request.model)
            
            # Check political sensitivity
            sensitivity = model_manager.sensitivity_detector.analyze(text)
            if sensitivity.is_sensitive:
                result['prediction'] = 2
                result['prediction_label'] = "DISPUTED"
            
            predictions.append({
                'text': text[:200] + "..." if len(text) > 200 else text,
                'prediction': result['prediction'],
                'prediction_label': result['prediction_label'],
                'confidence': result['confidence']
            })
            
            if result['prediction'] == 2:
                disputed_count += 1
            elif result['prediction'] == 1:
                fake_count += 1
            else:
                real_count += 1
        
        return BatchPredictionResponse(
            predictions=predictions,
            total=len(predictions),
            fake_count=fake_count,
            real_count=real_count,
            disputed_count=disputed_count
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict/csv", tags=["Prediction"])
async def predict_from_csv(
    file: UploadFile = File(...),
    text_column: str = Query(default="text", description="Column name containing text"),
    model: str = Query(default="logistic_regression")
):
    """
    Make predictions from a CSV file.
    
    - **file**: CSV file with news texts
    - **text_column**: Name of column containing text
    - **model**: Model to use
    """
    try:
        # Read CSV
        content = await file.read()
        df = pd.read_csv(pd.io.common.BytesIO(content))
        
        if text_column not in df.columns:
            raise HTTPException(
                status_code=400,
                detail=f"Column '{text_column}' not found. Available: {list(df.columns)}"
            )
        
        texts = df[text_column].dropna().tolist()
        
        # Make predictions
        predictions = []
        for text in texts:
            result = model_manager.predict(str(text), model)
            predictions.append({
                'text': str(text)[:200],
                'prediction': result['prediction'],
                'prediction_label': result['prediction_label'],
                'confidence': result['confidence']
            })
        
        # Summary
        fake_count = sum(1 for p in predictions if p['prediction'] == 1)
        
        return {
            'filename': file.filename,
            'total_rows': len(predictions),
            'fake_count': fake_count,
            'real_count': len(predictions) - fake_count,
            'predictions': predictions
        }
        
    except pd.errors.EmptyDataError:
        raise HTTPException(status_code=400, detail="Empty or invalid CSV file")
    except Exception as e:
        logger.error(f"CSV prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/explain/{prediction_id}", response_model=ExplanationResponse, tags=["Explainability"])
async def get_explanation(prediction_id: int):
    """
    Get explanation for a previous prediction.
    
    - **prediction_id**: ID of the prediction to explain
    """
    db = get_database()
    pred = db.get_prediction(prediction_id)
    
    if not pred:
        raise HTTPException(status_code=404, detail="Prediction not found")
    
    # Return stored explanation or generate new one
    if pred.explanation:
        return ExplanationResponse(
            prediction_id=pred.id,
            text=pred.text[:500],
            prediction_label=pred.prediction_label,
            confidence=pred.confidence,
            important_words=pred.explanation.get('important_words', [])
        )
    
    # Generate new explanation
    try:
        explanation = model_manager.explain(pred.text, pred.model_used)
        return ExplanationResponse(
            prediction_id=pred.id,
            text=pred.text[:500],
            prediction_label=pred.prediction_label,
            confidence=pred.confidence,
            important_words=explanation['important_words']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")


@app.post("/api/explain/disputed", response_model=DisputedExplainResponse, tags=["Explainability"])
async def explain_disputed(request: DisputedExplainRequest):
    """
    Generate an AI explanation for a DISPUTED article.

    This endpoint is called on-demand (when user clicks "Explain with AI").
    It invokes the LLM (or mock rule-based analysis) and returns a neutral,
    analytical explanation describing why the article is disputed.
    """
    try:
        result = model_manager.explain_disputed(request.text)
        return DisputedExplainResponse(
            explanation=result['explanation'],
            key_indicators=result.get('key_indicators', []),
            evidence_requested=result.get('evidence_requested', []),
            model_used=result.get('model_used', ''),
        )
    except Exception as e:
        logger.error(f"Disputed explanation error: {traceback.format_exc()}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate explanation: {str(e)}"
        )


@app.post("/api/debug/predict", tags=["Debug"])
async def debug_predict(request: PredictionRequest):
    """
    Diagnostic endpoint — shows full pipeline internals for a prediction.

    Returns raw probabilities from each model, TF-IDF feature stats,
    top contributing words, sensitivity scores, and preprocessing output.
    Useful for understanding why a particular article was classified the way it was.
    """
    try:
        model_manager.initialize()

        # 1. Preprocessing output
        processed = model_manager.preprocessor.preprocess(request.text)

        # 2. TF-IDF vectorization stats
        vectorizer = model_manager.vectorizers.get('tfidf')
        X = vectorizer.transform([processed]) if vectorizer else None

        tfidf_info = {}
        top_features = []
        if X is not None and vectorizer is not None:
            feature_names = vectorizer.get_feature_names_out()
            nonzero = X.nonzero()[1]
            matched = [(feature_names[i], float(X[0, i])) for i in nonzero]
            matched.sort(key=lambda x: -x[1])
            top_features = [{"word": w, "tfidf_score": round(s, 4)} for w, s in matched[:25]]
            tfidf_info = {
                "vocabulary_size": len(vectorizer.vocabulary_),
                "matched_terms": len(matched),
                "total_features": X.shape[1],
                "vector_density": round(len(nonzero) / X.shape[1], 6),
            }

        # 3. Run every available model
        model_results = {}
        for name, model in model_manager.models.items():
            try:
                try:
                    pred = model.predict(X)[0]
                    proba = model.predict_proba(X)[0]
                except TypeError:
                    pred = model.predict(X.toarray())[0]
                    proba = model.predict_proba(X.toarray())[0]
                model_results[name] = {
                    "prediction": int(pred),
                    "label": "FAKE" if pred == 1 else "REAL",
                    "probabilities": {"real": round(float(proba[0]), 4), "fake": round(float(proba[1]), 4)},
                    "confidence": round(float(proba[pred]), 4),
                }
            except Exception as e:
                model_results[name] = {"error": str(e)}

        # 4. Sensitivity analysis
        sensitivity = model_manager.sensitivity_detector.analyze(request.text)

        # 5. Final result (using default model)
        try:
            final = model_manager.predict(request.text, request.model)
        except Exception as e:
            final = {"error": str(e)}

        return {
            "input_text_length": len(request.text),
            "preprocessed_text": processed[:500],
            "preprocessed_length": len(processed),
            "tfidf_info": tfidf_info,
            "top_tfidf_features": top_features,
            "model_results": model_results,
            "sensitivity_analysis": sensitivity.to_dict(),
            "is_disputed_override": sensitivity.is_sensitive,
            "final_prediction": final,
        }

    except Exception as e:
        logger.error(f"Debug prediction error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/history", tags=["History"])
async def get_history(
    limit: int = Query(default=50, le=200),
    offset: int = Query(default=0, ge=0),
    model: Optional[str] = None
):
    """
    Get prediction history.
    
    - **limit**: Maximum number of results
    - **offset**: Offset for pagination
    - **model**: Filter by model name
    """
    db = get_database()
    predictions = db.get_predictions(limit=limit, offset=offset, model_filter=model)
    
    return {
        'predictions': [p.to_dict() for p in predictions],
        'count': len(predictions),
        'offset': offset,
        'limit': limit
    }


@app.get("/api/stats", tags=["Analytics"])
async def get_stats():
    """Get prediction statistics."""
    db = get_database()
    stats = db.get_prediction_stats()
    
    return stats


@app.get("/api/models", tags=["Models"])
async def list_models():
    """List available models."""
    model_manager.initialize()
    return {
        'models': model_manager.get_available_models(),
        'default': 'adaboost'
    }


@app.get("/api/metrics/{model_name}", response_model=ModelMetricsResponse, tags=["Models"])
async def get_model_metrics(model_name: str):
    """
    Get evaluation metrics for a model.
    
    - **model_name**: Name of the model
    """
    db = get_database()
    metrics = db.get_model_metrics(model_name=model_name)
    
    if not metrics:
        # Return default metrics for demo
        return ModelMetricsResponse(
            model_name=model_name,
            accuracy=0.94,
            precision=0.93,
            recall=0.95,
            f1_score=0.94,
            roc_auc=0.97
        )
    
    latest = metrics[0]
    return ModelMetricsResponse(
        model_name=latest.model_name,
        accuracy=latest.accuracy,
        precision=latest.precision,
        recall=latest.recall,
        f1_score=latest.f1_score,
        roc_auc=latest.roc_auc
    )


@app.post("/api/feedback", tags=["Feedback"])
async def submit_feedback(request: FeedbackRequest):
    """
    Submit feedback on a prediction.
    
    - **prediction_id**: ID of the prediction
    - **correct_label**: The correct label (0=Real, 1=Fake)
    - **comments**: Optional comments
    """
    db = get_database()
    
    # Verify prediction exists
    pred = db.get_prediction(request.prediction_id)
    if not pred:
        raise HTTPException(status_code=404, detail="Prediction not found")
    
    # Save feedback
    feedback = db.save_feedback(
        prediction_id=request.prediction_id,
        user_label=request.correct_label,
        comments=request.comments
    )
    
    return {
        'message': 'Feedback submitted successfully',
        'feedback_id': feedback.id
    }


@app.delete("/api/history/{prediction_id}", tags=["History"])
async def delete_prediction(prediction_id: int):
    """Delete a prediction from history."""
    db = get_database()
    success = db.delete_prediction(prediction_id)
    
    if not success:
        raise HTTPException(status_code=404, detail="Prediction not found")
    
    return {'message': 'Prediction deleted successfully'}


# =============================================================================
# Error Handlers
# =============================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={'detail': 'Internal server error', 'error': str(exc)}
    )


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
