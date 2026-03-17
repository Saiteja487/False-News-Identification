"""
Retrain Models with Comprehensive Dataset.

Loads the comprehensive training data, trains all classical models with
proper TF-IDF configuration, evaluates them, and saves the artifacts.

This replaces the 50-sample synthetic models with properly trained ones.
"""

import warnings
warnings.filterwarnings('ignore')

import sys
import numpy as np
import pandas as pd
import joblib
import logging
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import TextPreprocessor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def retrain_all():
    """Retrain all models with the comprehensive dataset."""

    # ── 1. Load data ─────────────────────────────────────────────────────
    data_path = PROJECT_ROOT / "data" / "training" / "comprehensive_news.csv"
    if not data_path.exists():
        logger.error(f"Training data not found at {data_path}. Run generate_training_data.py first.")
        sys.exit(1)

    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} samples (REAL={int((df.label==0).sum())}, FAKE={int((df.label==1).sum())})")

    # ── 2. Preprocess ────────────────────────────────────────────────────
    preprocessor = TextPreprocessor()
    texts = df['text'].tolist()
    labels = df['label'].values

    logger.info("Preprocessing texts...")
    processed = [preprocessor.preprocess(t) for t in texts]

    # ── 3. Train/test split ──────────────────────────────────────────────
    X_train_txt, X_test_txt, y_train, y_test, train_raw, test_raw = train_test_split(
        processed, labels, texts,
        test_size=0.2, random_state=42, stratify=labels
    )
    logger.info(f"Train: {len(X_train_txt)}, Test: {len(X_test_txt)}")

    # ── 4. TF-IDF Vectorizer ────────────────────────────────────────────
    # Key improvements over the old 676-vocab vectorizer:
    #   - max_features=15000 (room for real vocabulary)
    #   - ngram_range=(1,2) for bigrams (trigrams overfit on small data)
    #   - min_df=1 to retain all terms (small but diverse corpus)
    #   - max_df=0.92 to filter ultra-common words
    #   - sublinear_tf=True for logarithmic TF scaling
    tfidf = TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.92,
        sublinear_tf=True,
        strip_accents='unicode',
        token_pattern=r'\w{2,}',
        norm='l2'
    )
    X_train = tfidf.fit_transform(X_train_txt)
    X_test = tfidf.transform(X_test_txt)
    vocab_size = len(tfidf.vocabulary_)
    logger.info(f"TF-IDF vocabulary: {vocab_size} terms (was 676)")

    # ── 5. Train models ─────────────────────────────────────────────────
    models_dir = PROJECT_ROOT / "models" / "classical"
    features_dir = PROJECT_ROOT / "models" / "features"
    models_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # --- Logistic Regression ---
    logger.info("Training Logistic Regression...")
    lr = LogisticRegression(
        max_iter=1000,
        C=1.0,
        class_weight='balanced',
        solver='lbfgs',
        random_state=42
    )
    lr.fit(X_train, y_train)
    results['logistic_regression'] = _evaluate(lr, X_test, y_test, 'Logistic Regression')
    joblib.dump({'model': lr}, models_dir / "logistic_regression.joblib")

    # --- Naive Bayes ---
    logger.info("Training Naive Bayes...")
    nb = MultinomialNB(alpha=0.5)
    nb.fit(X_train, y_train)
    results['naive_bayes'] = _evaluate(nb, X_test, y_test, 'Naive Bayes')
    joblib.dump({'model': nb}, models_dir / "naive_bayes.joblib")

    # --- Random Forest ---
    logger.info("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=3,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    results['random_forest'] = _evaluate(rf, X_test, y_test, 'Random Forest')
    joblib.dump({'model': rf}, models_dir / "random_forest.joblib")

    # --- AdaBoost (with calibration) ---
    logger.info("Training AdaBoost...")
    ada_base = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2),
        n_estimators=200,
        learning_rate=0.1,
        random_state=42
    )
    ada_base.fit(X_train.toarray(), y_train)
    # Calibrate for proper probability estimates
    ada_cal = CalibratedClassifierCV(ada_base, cv=3)
    ada_cal.fit(X_train.toarray(), y_train)
    results['adaboost'] = _evaluate(ada_cal, X_test, y_test, 'AdaBoost (calibrated)', to_array=True)
    joblib.dump({'model': ada_cal}, models_dir / "adaboost.joblib")

    # ── 6. Save TF-IDF vectorizer ────────────────────────────────────────
    joblib.dump(tfidf, features_dir / "tfidf_vectorizer.joblib")
    logger.info("Saved TF-IDF vectorizer")

    # ── 7. Cross-validation summary ─────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("CROSS-VALIDATION SUMMARY (5-fold on full data)")
    logger.info("=" * 60)
    X_full = tfidf.transform(processed)
    for name, model_obj in [('LR', lr), ('NB', nb), ('RF', rf)]:
        scores = cross_val_score(model_obj, X_full, labels, cv=5, scoring='f1')
        logger.info(f"  {name:4s}: F1 = {scores.mean():.4f} (+/- {scores.std():.4f})")

    # ── 8. Live test with the five sample articles ───────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("LIVE TEST: 5 Sample Articles")
    logger.info("=" * 60)

    test_articles = [
        ("REAL", "The Ministry of Education today announced the launch of a centralized digital scholarship portal aimed at streamlining financial aid access for students across the country. According to official statements, the platform integrates multiple state and national-level schemes into a single application system. Officials stated that the portal will reduce processing time, minimize documentation errors, and improve transparency."),
        ("FAKE", "In a groundbreaking discovery, scientists have reportedly proven that drinking two cups of coffee per day completely removes the human need for sleep. The study allegedly shows that caffeine permanently rewires the brain, allowing individuals to remain active 24 hours a day without fatigue. Experts claim this finding will revolutionize productivity and could replace traditional sleep cycles. However, no official research paper or institution has been cited."),
        ("FAKE", "According to anonymous insiders, a confidential government report has confirmed that all forms of taxation will be abolished starting next month. The alleged decision is said to be part of a hidden economic strategy. No official spokesperson or department has verified the information."),
    ]

    for expected, article in test_articles:
        proc = preprocessor.preprocess(article)
        X = tfidf.transform([proc])
        for mname, model_obj in [('LR', lr), ('NB', nb), ('RF', rf), ('AdaBoost', ada_cal)]:
            if mname == 'AdaBoost':
                pred = model_obj.predict(X.toarray())[0]
                prob = model_obj.predict_proba(X.toarray())[0]
            else:
                pred = model_obj.predict(X)[0]
                prob = model_obj.predict_proba(X)[0]
            label = 'FAKE' if pred == 1 else 'REAL'
            logger.info(f"  [{expected}] {mname:10s} → {label} (real={prob[0]:.3f}, fake={prob[1]:.3f})")
        logger.info("")

    logger.info("Retraining complete. All models and vectorizer saved.")
    return results


def _evaluate(model, X_test, y_test, name, to_array=False):
    """Evaluate model and print metrics."""
    X = X_test.toarray() if to_array else X_test
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    logger.info(f"  {name}: Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}")

    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}


if __name__ == "__main__":
    retrain_all()
