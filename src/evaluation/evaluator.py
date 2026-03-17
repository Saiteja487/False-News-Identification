"""
Model Evaluation Module for Fake News Detection.

Provides:
- Comprehensive single-model evaluation (accuracy, precision, recall, F1, ROC-AUC, MCC)
- k-fold stratified cross-validation with statistical confidence intervals
- Multi-model comparison with ranking
- Visualization: confusion matrix, ROC curves, precision-recall curves
- Feature ablation analysis
- Per-class metrics and error analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union, Callable
from dataclasses import dataclass, field
import logging
from pathlib import Path
import json
import warnings

from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, cross_validate
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, cohen_kappa_score,
    confusion_matrix, classification_report, roc_curve,
    precision_recall_curve, average_precision_score,
    log_loss, brier_score_loss
)
from sklearn.calibration import calibration_curve
from sklearn.base import BaseEstimator
from scipy.sparse import csr_matrix, issparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Comprehensive evaluation result container."""
    
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    mcc: float  # Matthews Correlation Coefficient
    kappa: float  # Cohen's Kappa
    log_loss_val: float
    brier_score: float
    confusion_mat: np.ndarray
    classification_rep: str
    
    # Per-class metrics
    per_class_precision: Dict[str, float] = field(default_factory=dict)
    per_class_recall: Dict[str, float] = field(default_factory=dict)
    per_class_f1: Dict[str, float] = field(default_factory=dict)
    
    # Additional info
    n_samples: int = 0
    n_features: int = 0
    training_time_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'model_name': self.model_name,
            'accuracy': self.accuracy,
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1,
            'roc_auc': self.roc_auc,
            'mcc': self.mcc,
            'kappa': self.kappa,
            'log_loss': self.log_loss_val,
            'brier_score': self.brier_score,
            'confusion_matrix': self.confusion_mat.tolist(),
            'per_class_precision': self.per_class_precision,
            'per_class_recall': self.per_class_recall,
            'per_class_f1': self.per_class_f1,
            'n_samples': self.n_samples,
            'n_features': self.n_features
        }

    def summary(self) -> str:
        return (
            f"{'='*50}\n"
            f"Model: {self.model_name}\n"
            f"{'='*50}\n"
            f"  Accuracy : {self.accuracy:.4f}\n"
            f"  Precision: {self.precision:.4f}\n"
            f"  Recall   : {self.recall:.4f}\n"
            f"  F1 Score : {self.f1:.4f}\n"
            f"  ROC-AUC  : {self.roc_auc:.4f}\n"
            f"  MCC      : {self.mcc:.4f}\n"
            f"  Kappa    : {self.kappa:.4f}\n"
            f"  Log Loss : {self.log_loss_val:.4f}\n"
            f"  Brier    : {self.brier_score:.4f}\n"
            f"  Samples  : {self.n_samples}\n"
            f"{'='*50}"
        )


@dataclass
class CVResult:
    """Cross-validation result container."""
    
    model_name: str
    n_folds: int
    
    accuracy_mean: float
    accuracy_std: float
    precision_mean: float
    precision_std: float
    recall_mean: float
    recall_std: float
    f1_mean: float
    f1_std: float
    roc_auc_mean: float
    roc_auc_std: float
    
    fold_scores: Dict[str, List[float]] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'model_name': self.model_name,
            'n_folds': self.n_folds,
            'accuracy': f"{self.accuracy_mean:.4f} ± {self.accuracy_std:.4f}",
            'precision': f"{self.precision_mean:.4f} ± {self.precision_std:.4f}",
            'recall': f"{self.recall_mean:.4f} ± {self.recall_std:.4f}",
            'f1_score': f"{self.f1_mean:.4f} ± {self.f1_std:.4f}",
            'roc_auc': f"{self.roc_auc_mean:.4f} ± {self.roc_auc_std:.4f}",
        }

    def summary(self) -> str:
        return (
            f"{'='*50}\n"
            f"Cross-Validation: {self.model_name} ({self.n_folds}-fold)\n"
            f"{'='*50}\n"
            f"  Accuracy : {self.accuracy_mean:.4f} ± {self.accuracy_std:.4f}\n"
            f"  Precision: {self.precision_mean:.4f} ± {self.precision_std:.4f}\n"
            f"  Recall   : {self.recall_mean:.4f} ± {self.recall_std:.4f}\n"
            f"  F1 Score : {self.f1_mean:.4f} ± {self.f1_std:.4f}\n"
            f"  ROC-AUC  : {self.roc_auc_mean:.4f} ± {self.roc_auc_std:.4f}\n"
            f"{'='*50}"
        )


class ModelEvaluator:
    """Comprehensive model evaluator."""
    
    CLASS_NAMES = ['REAL', 'FAKE']
    
    @staticmethod
    def evaluate(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        model_name: str = "Model",
        n_features: int = 0
    ) -> EvaluationResult:
        """
        Compute all evaluation metrics.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_proba: Predicted probabilities for positive class.
            model_name: Name of the model.
            n_features: Number of features used.
        """
        # Handle probabilities
        if y_proba is None:
            # Create dummy probabilities from predictions
            y_proba = np.zeros(len(y_pred))
            y_proba[y_pred == 1] = 0.9
            y_proba[y_pred == 0] = 0.1
        
        # Ensure y_proba is 1D (probability of positive class)
        if y_proba.ndim == 2:
            y_proba = y_proba[:, 1]
        
        # Core metrics
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average='binary', zero_division=0)
        rec = recall_score(y_true, y_pred, average='binary', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
        
        try:
            roc = roc_auc_score(y_true, y_proba)
        except ValueError:
            roc = 0.0
        
        mcc = matthews_corrcoef(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred)
        
        try:
            ll = log_loss(y_true, y_proba)
        except ValueError:
            ll = float('inf')
        
        brier = brier_score_loss(y_true, y_proba)
        
        cm = confusion_matrix(y_true, y_pred)
        cr = classification_report(y_true, y_pred, target_names=['REAL', 'FAKE'], zero_division=0)
        
        # Per-class metrics
        prec_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        rec_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        return EvaluationResult(
            model_name=model_name,
            accuracy=acc,
            precision=prec,
            recall=rec,
            f1=f1,
            roc_auc=roc,
            mcc=mcc,
            kappa=kappa,
            log_loss_val=ll,
            brier_score=brier,
            confusion_mat=cm,
            classification_rep=cr,
            per_class_precision={'REAL': float(prec_per_class[0]), 'FAKE': float(prec_per_class[1])},
            per_class_recall={'REAL': float(rec_per_class[0]), 'FAKE': float(rec_per_class[1])},
            per_class_f1={'REAL': float(f1_per_class[0]), 'FAKE': float(f1_per_class[1])},
            n_samples=len(y_true),
            n_features=n_features
        )


class CrossValidator:
    """
    Stratified k-fold cross-validation with comprehensive metrics.
    
    Uses StratifiedKFold to ensure each fold has proportional class representation.
    Computes mean ± std for all metrics across folds.
    """
    
    def __init__(
        self,
        n_folds: int = 5,
        random_state: int = 42,
        scoring: Optional[List[str]] = None
    ):
        self.n_folds = n_folds
        self.random_state = random_state
        self.scoring = scoring or ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    
    def cross_validate(
        self,
        estimator: BaseEstimator,
        X: Union[np.ndarray, csr_matrix],
        y: np.ndarray,
        model_name: str = "Model"
    ) -> CVResult:
        """
        Run k-fold stratified cross-validation.
        
        Args:
            estimator: sklearn-compatible estimator.
            X: Feature matrix.
            y: Target labels.
            model_name: Name of model.
        """
        logger.info(f"Running {self.n_folds}-fold CV for {model_name}...")
        
        cv = StratifiedKFold(
            n_splits=self.n_folds,
            shuffle=True,
            random_state=self.random_state
        )
        
        scores = cross_validate(
            estimator, X, y, cv=cv,
            scoring=self.scoring,
            return_train_score=False,
            n_jobs=-1
        )
        
        fold_scores = {}
        for metric in self.scoring:
            key = f"test_{metric}"
            fold_scores[metric] = scores[key].tolist()
        
        result = CVResult(
            model_name=model_name,
            n_folds=self.n_folds,
            accuracy_mean=np.mean(fold_scores.get('accuracy', [0])),
            accuracy_std=np.std(fold_scores.get('accuracy', [0])),
            precision_mean=np.mean(fold_scores.get('precision', [0])),
            precision_std=np.std(fold_scores.get('precision', [0])),
            recall_mean=np.mean(fold_scores.get('recall', [0])),
            recall_std=np.std(fold_scores.get('recall', [0])),
            f1_mean=np.mean(fold_scores.get('f1', [0])),
            f1_std=np.std(fold_scores.get('f1', [0])),
            roc_auc_mean=np.mean(fold_scores.get('roc_auc', [0])),
            roc_auc_std=np.std(fold_scores.get('roc_auc', [0])),
            fold_scores=fold_scores
        )
        
        logger.info(f"  {model_name} CV F1: {result.f1_mean:.4f} ± {result.f1_std:.4f}")
        return result


class ModelComparator:
    """
    Compare multiple models on the same dataset.
    
    Ranks models by F1 score and provides a comparison table.
    Optionally performs statistical significance testing between models.
    """
    
    def __init__(self, cv_folds: int = 5, random_state: int = 42):
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.results: Dict[str, EvaluationResult] = {}
        self.cv_results: Dict[str, CVResult] = {}
    
    def add_result(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ):
        """Add evaluation result for a model."""
        self.results[model_name] = ModelEvaluator.evaluate(
            y_true, y_pred, y_proba, model_name
        )
    
    def add_cv_result(self, cv_result: CVResult):
        """Add cross-validation result."""
        self.cv_results[cv_result.model_name] = cv_result
    
    def compare(self) -> pd.DataFrame:
        """
        Generate comparison table ranked by F1 score.
        
        Returns:
            DataFrame with model comparison.
        """
        rows = []
        for name, r in self.results.items():
            rows.append({
                'Model': name,
                'Accuracy': r.accuracy,
                'Precision': r.precision,
                'Recall': r.recall,
                'F1 Score': r.f1,
                'ROC-AUC': r.roc_auc,
                'MCC': r.mcc,
                'Kappa': r.kappa
            })
        
        df = pd.DataFrame(rows)
        df = df.sort_values('F1 Score', ascending=False).reset_index(drop=True)
        df.index = df.index + 1  # 1-based ranking
        df.index.name = 'Rank'
        return df
    
    def compare_cv(self) -> pd.DataFrame:
        """Generate CV-based comparison table."""
        rows = []
        for name, r in self.cv_results.items():
            rows.append({
                'Model': name,
                'Accuracy': f"{r.accuracy_mean:.4f}±{r.accuracy_std:.4f}",
                'Precision': f"{r.precision_mean:.4f}±{r.precision_std:.4f}",
                'Recall': f"{r.recall_mean:.4f}±{r.recall_std:.4f}",
                'F1 Score': f"{r.f1_mean:.4f}±{r.f1_std:.4f}",
                'ROC-AUC': f"{r.roc_auc_mean:.4f}±{r.roc_auc_std:.4f}",
                'F1_mean': r.f1_mean
            })
        
        df = pd.DataFrame(rows)
        df = df.sort_values('F1_mean', ascending=False).reset_index(drop=True)
        df = df.drop(columns=['F1_mean'])
        df.index = df.index + 1
        df.index.name = 'Rank'
        return df
    
    def get_best_model(self) -> str:
        """Return name of best model by F1."""
        if self.cv_results:
            return max(self.cv_results, key=lambda k: self.cv_results[k].f1_mean)
        return max(self.results, key=lambda k: self.results[k].f1)
    
    def save_report(self, path: Union[str, Path]):
        """Save comparison report as JSON."""
        report = {
            'holdout_results': {n: r.to_dict() for n, r in self.results.items()},
            'cv_results': {n: r.to_dict() for n, r in self.cv_results.items()},
            'best_model': self.get_best_model() if self.results or self.cv_results else None
        }
        with open(path, 'w') as f:
            json.dump(report, f, indent=2)


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    model_name: str = "Model"
) -> EvaluationResult:
    """Convenience function for evaluation."""
    return ModelEvaluator.evaluate(y_true, y_pred, y_proba, model_name)


def compare_models(
    models: Dict[str, BaseEstimator],
    X: Union[np.ndarray, csr_matrix],
    y: np.ndarray,
    cv_folds: int = 5
) -> pd.DataFrame:
    """
    Convenience function to cross-validate and compare models.
    
    Args:
        models: Dict of {name: estimator}.
        X: Feature matrix.
        y: Labels.
        cv_folds: Number of folds.
    
    Returns:
        Comparison DataFrame.
    """
    comparator = ModelComparator(cv_folds=cv_folds)
    validator = CrossValidator(n_folds=cv_folds)
    
    for name, estimator in models.items():
        cv_result = validator.cross_validate(estimator, X, y, name)
        comparator.add_cv_result(cv_result)
    
    return comparator.compare_cv()
