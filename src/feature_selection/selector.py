"""
Feature Selection for Fake News Detection.
Implements Information Gain (Mutual Information) and Sequential Forward Selection (SFS).

Information Gain:
    Measures the reduction in entropy (uncertainty) of the target variable
    given knowledge of a feature. Equivalent to Mutual Information for
    discrete targets. Features with higher IG are more discriminative.
    
    IG(Y; X) = H(Y) - H(Y|X)
    
Sequential Forward Selection (SFS):
    A greedy wrapper method that starts with an empty feature set and
    iteratively adds the feature that maximizes a given scoring metric
    (e.g., cross-validated F1 score) until a stopping criterion is met.
"""

import numpy as np
from typing import List, Optional, Tuple, Union, Dict, Any, Callable
from dataclasses import dataclass, field
import logging
from pathlib import Path
import json

from sklearn.feature_selection import mutual_info_classif, SelectKBest
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from scipy.sparse import csr_matrix, issparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SelectionResult:
    """Container for feature selection results."""
    method: str
    n_features_in: int
    n_features_selected: int
    selected_indices: List[int]
    selected_names: Optional[List[str]]
    feature_scores: Dict[str, float]
    cv_score_before: Optional[float] = None
    cv_score_after: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'method': self.method,
            'n_features_in': self.n_features_in,
            'n_features_selected': self.n_features_selected,
            'selected_indices': self.selected_indices,
            'selected_names': self.selected_names,
            'cv_score_before': self.cv_score_before,
            'cv_score_after': self.cv_score_after,
            'top_features': dict(
                sorted(self.feature_scores.items(), key=lambda x: x[1], reverse=True)[:30]
            )
        }

    def save(self, path: Union[str, Path]):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


class InformationGainSelector:
    """
    Information Gain (Mutual Information) based feature selector.
    
    Ranks features by their mutual information with the target variable.
    MI measures the amount of information obtained about the target
    through observing the feature. Unlike chi-squared, MI captures
    non-linear statistical dependencies.
    
    Formula:
        I(X;Y) = sum_{y in Y} sum_{x in X} p(x,y) * log(p(x,y) / (p(x)*p(y)))
    
    For continuous features, sklearn uses a k-nearest-neighbors approach
    (Kraskov et al., 2004) to estimate MI.
    """

    def __init__(
        self,
        n_features: int = 500,
        random_state: int = 42,
        n_neighbors: int = 3,
        discrete_features: Union[bool, str] = 'auto'
    ):
        """
        Args:
            n_features: Number of top features to select.
            random_state: Seed for reproducibility.
            n_neighbors: KNN parameter for MI estimation on continuous features.
            discrete_features: Whether features are discrete ('auto' auto-detects sparse).
        """
        self.n_features = n_features
        self.random_state = random_state
        self.n_neighbors = n_neighbors
        self.discrete_features = discrete_features

        self.mi_scores_: Optional[np.ndarray] = None
        self.selected_indices_: Optional[np.ndarray] = None
        self.is_fitted = False

    def fit(
        self,
        X: Union[np.ndarray, csr_matrix],
        y: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> 'InformationGainSelector':
        """
        Compute mutual information scores and select top-k features.
        
        Args:
            X: Feature matrix (n_samples, n_features).
            y: Target labels.
            feature_names: Optional feature names for reporting.
        """
        n_samples, n_features_total = X.shape
        k = min(self.n_features, n_features_total)

        logger.info(
            f"Computing Information Gain for {n_features_total} features "
            f"(selecting top {k})..."
        )

        # Determine if features are discrete (sparse TF-IDF is continuous)
        discrete = self.discrete_features
        if discrete == 'auto':
            discrete = False  # TF-IDF features are continuous

        self.mi_scores_ = mutual_info_classif(
            X, y,
            discrete_features=discrete,
            n_neighbors=self.n_neighbors,
            random_state=self.random_state
        )

        # Rank and select top-k
        self.selected_indices_ = np.argsort(self.mi_scores_)[-k:][::-1]
        self.feature_names_ = feature_names
        self.is_fitted = True

        logger.info(
            f"Information Gain selection complete. "
            f"Top MI score: {self.mi_scores_[self.selected_indices_[0]]:.6f}, "
            f"Bottom selected MI: {self.mi_scores_[self.selected_indices_[-1]]:.6f}"
        )
        return self

    def transform(self, X: Union[np.ndarray, csr_matrix]) -> Union[np.ndarray, csr_matrix]:
        """Select the top-k features from X."""
        if not self.is_fitted:
            raise ValueError("Selector not fitted. Call fit() first.")
        return X[:, self.selected_indices_]

    def fit_transform(
        self,
        X: Union[np.ndarray, csr_matrix],
        y: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> Union[np.ndarray, csr_matrix]:
        self.fit(X, y, feature_names)
        return self.transform(X)

    def get_scores(self, feature_names: Optional[List[str]] = None) -> Dict[str, float]:
        """Return {feature_name: MI_score} for all features."""
        names = feature_names or self.feature_names_
        if names is None:
            names = [f"feature_{i}" for i in range(len(self.mi_scores_))]
        return {name: float(score) for name, score in zip(names, self.mi_scores_)}

    def get_result(self, feature_names: Optional[List[str]] = None) -> SelectionResult:
        names = feature_names or self.feature_names_
        selected_names = None
        if names is not None:
            selected_names = [names[i] for i in self.selected_indices_]
        return SelectionResult(
            method='InformationGain',
            n_features_in=len(self.mi_scores_),
            n_features_selected=len(self.selected_indices_),
            selected_indices=self.selected_indices_.tolist(),
            selected_names=selected_names,
            feature_scores=self.get_scores(names)
        )


class SequentialForwardSelector:
    """
    Sequential Forward Selection (SFS).
    
    Greedy wrapper-based feature selection that iteratively adds features
    to maximize a cross-validated scoring metric.
    
    Algorithm:
        1. Start with empty feature set S = {}
        2. For each remaining feature f_i:
             Evaluate score(S ∪ {f_i}) using k-fold CV
        3. Add the feature f* that maximizes score
        4. Repeat until |S| = n_features or score does not improve
    
    This is computationally expensive: O(n_features * n_selected * CV_folds)
    but provides wrapped evaluation that accounts for feature interactions.
    """

    def __init__(
        self,
        estimator: Optional[BaseEstimator] = None,
        n_features: int = 100,
        scoring: str = 'f1',
        cv: int = 3,
        tolerance: float = 0.001,
        random_state: int = 42,
        verbose: bool = True
    ):
        """
        Args:
            estimator: sklearn estimator for evaluation. Default: LogisticRegression.
            n_features: Maximum number of features to select.
            scoring: Scoring metric for CV ('f1', 'accuracy', 'roc_auc').
            cv: Number of CV folds.
            tolerance: Minimum improvement to continue adding features.
            random_state: Seed for reproducibility.
            verbose: Whether to log progress.
        """
        self.estimator = estimator or LogisticRegression(
            max_iter=1000, class_weight='balanced', random_state=random_state
        )
        self.n_features = n_features
        self.scoring = scoring
        self.cv = cv
        self.tolerance = tolerance
        self.random_state = random_state
        self.verbose = verbose

        self.selected_indices_: List[int] = []
        self.selection_history_: List[Dict[str, Any]] = []
        self.is_fitted = False

    def fit(
        self,
        X: Union[np.ndarray, csr_matrix],
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        candidate_indices: Optional[List[int]] = None
    ) -> 'SequentialForwardSelector':
        """
        Run SFS to select features.
        
        Args:
            X: Full feature matrix.
            y: Target labels.
            feature_names: Optional feature names.
            candidate_indices: Optional subset of feature indices to consider
                (useful after IG pre-filtering).
        """
        n_samples, n_features_total = X.shape
        k = min(self.n_features, n_features_total)

        if candidate_indices is not None:
            remaining = list(candidate_indices)
        else:
            remaining = list(range(n_features_total))

        self.selected_indices_ = []
        self.selection_history_ = []
        self.feature_names_ = feature_names
        best_score = -np.inf

        skf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)

        logger.info(
            f"Starting Sequential Forward Selection: "
            f"{len(remaining)} candidates → select up to {k} features"
        )

        for step in range(k):
            best_candidate = None
            best_candidate_score = -np.inf

            for candidate in remaining:
                trial_indices = self.selected_indices_ + [candidate]

                X_trial = X[:, trial_indices]
                if issparse(X_trial):
                    X_trial = X_trial.toarray()

                try:
                    scores = cross_val_score(
                        clone(self.estimator), X_trial, y,
                        cv=skf, scoring=self.scoring, n_jobs=-1
                    )
                    mean_score = scores.mean()
                except Exception:
                    mean_score = -np.inf

                if mean_score > best_candidate_score:
                    best_candidate_score = mean_score
                    best_candidate = candidate

            # Check improvement
            improvement = best_candidate_score - best_score

            if best_candidate is not None and improvement > -self.tolerance:
                self.selected_indices_.append(best_candidate)
                remaining.remove(best_candidate)
                best_score = best_candidate_score

                feat_name = (
                    feature_names[best_candidate]
                    if feature_names and best_candidate < len(feature_names)
                    else f"feature_{best_candidate}"
                )

                self.selection_history_.append({
                    'step': step + 1,
                    'feature_index': best_candidate,
                    'feature_name': feat_name,
                    'score': float(best_candidate_score),
                    'improvement': float(improvement)
                })

                if self.verbose:
                    logger.info(
                        f"  Step {step+1}/{k}: Added '{feat_name}' "
                        f"(score={best_candidate_score:.4f}, Δ={improvement:+.4f})"
                    )

                # Early stopping if improvement is negligible
                if improvement < self.tolerance and step > 10:
                    logger.info(
                        f"  Early stopping at step {step+1}: "
                        f"improvement {improvement:.6f} < tolerance {self.tolerance}"
                    )
                    break
            else:
                logger.info(f"  No improving feature found at step {step+1}. Stopping.")
                break

        self.is_fitted = True
        logger.info(
            f"SFS complete: selected {len(self.selected_indices_)} features, "
            f"best CV score: {best_score:.4f}"
        )
        return self

    def transform(self, X: Union[np.ndarray, csr_matrix]) -> Union[np.ndarray, csr_matrix]:
        if not self.is_fitted:
            raise ValueError("Selector not fitted.")
        return X[:, self.selected_indices_]

    def fit_transform(
        self,
        X: Union[np.ndarray, csr_matrix],
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        candidate_indices: Optional[List[int]] = None
    ) -> Union[np.ndarray, csr_matrix]:
        self.fit(X, y, feature_names, candidate_indices)
        return self.transform(X)

    def get_result(self, feature_names: Optional[List[str]] = None) -> SelectionResult:
        names = feature_names or self.feature_names_
        selected_names = None
        feature_scores = {}
        if names:
            selected_names = [
                names[i] if i < len(names) else f"feature_{i}"
                for i in self.selected_indices_
            ]
        for entry in self.selection_history_:
            feature_scores[entry['feature_name']] = entry['score']
        return SelectionResult(
            method='SequentialForwardSelection',
            n_features_in=len(names) if names else 0,
            n_features_selected=len(self.selected_indices_),
            selected_indices=list(self.selected_indices_),
            selected_names=selected_names,
            feature_scores=feature_scores
        )


class FeatureSelectionPipeline:
    """
    Two-stage feature selection pipeline:
    
    Stage 1 (Filter): Information Gain to reduce from N features to top-K candidates.
    Stage 2 (Wrapper): SFS on the K candidates to find the optimal subset.
    
    This hybrid approach balances computational cost (IG is O(n)) with
    quality (SFS accounts for feature interactions).
    """

    def __init__(
        self,
        ig_top_k: int = 500,
        sfs_n_features: int = 100,
        estimator: Optional[BaseEstimator] = None,
        scoring: str = 'f1',
        cv: int = 3,
        random_state: int = 42,
        skip_sfs: bool = False
    ):
        """
        Args:
            ig_top_k: Number of features to keep after IG filtering.
            sfs_n_features: Number of features SFS should select.
            estimator: Estimator for SFS evaluation.
            scoring: CV scoring metric.
            cv: CV folds.
            random_state: Seed.
            skip_sfs: If True, only use IG (much faster).
        """
        self.ig_selector = InformationGainSelector(
            n_features=ig_top_k, random_state=random_state
        )
        self.sfs_selector = SequentialForwardSelector(
            estimator=estimator, n_features=sfs_n_features,
            scoring=scoring, cv=cv, random_state=random_state
        ) if not skip_sfs else None

        self.skip_sfs = skip_sfs
        self.is_fitted = False

    def fit(
        self,
        X: Union[np.ndarray, csr_matrix],
        y: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> 'FeatureSelectionPipeline':
        """Fit both stages."""
        logger.info("=" * 60)
        logger.info("FEATURE SELECTION PIPELINE")
        logger.info("=" * 60)

        # Stage 1: Information Gain
        logger.info("\n--- Stage 1: Information Gain Filtering ---")
        X_ig = self.ig_selector.fit_transform(X, y, feature_names)

        if self.sfs_selector is not None:
            # Stage 2: SFS on IG-filtered features
            logger.info("\n--- Stage 2: Sequential Forward Selection ---")
            ig_names = None
            if feature_names:
                ig_names = [feature_names[i] for i in self.ig_selector.selected_indices_]
            self.sfs_selector.fit(X_ig, y, feature_names=ig_names)

        self.is_fitted = True
        return self

    def transform(self, X: Union[np.ndarray, csr_matrix]) -> Union[np.ndarray, csr_matrix]:
        """Apply both stages of selection."""
        X_ig = self.ig_selector.transform(X)
        if self.sfs_selector is not None:
            return self.sfs_selector.transform(X_ig)
        return X_ig

    def fit_transform(
        self,
        X: Union[np.ndarray, csr_matrix],
        y: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> Union[np.ndarray, csr_matrix]:
        self.fit(X, y, feature_names)
        return self.transform(X)

    def get_selected_feature_names(self, feature_names: List[str]) -> List[str]:
        """Get names of finally selected features."""
        ig_names = [feature_names[i] for i in self.ig_selector.selected_indices_]
        if self.sfs_selector is not None:
            return [ig_names[i] for i in self.sfs_selector.selected_indices_]
        return ig_names


def select_features(
    X: Union[np.ndarray, csr_matrix],
    y: np.ndarray,
    method: str = 'information_gain',
    n_features: int = 500,
    feature_names: Optional[List[str]] = None,
    **kwargs
) -> Tuple[Union[np.ndarray, csr_matrix], SelectionResult]:
    """
    Convenience function for feature selection.
    
    Args:
        X: Feature matrix.
        y: Target labels.
        method: 'information_gain', 'sfs', or 'pipeline'.
        n_features: Number of features to select.
        feature_names: Optional feature names.
        
    Returns:
        Tuple of (selected_features, SelectionResult).
    """
    if method == 'information_gain':
        selector = InformationGainSelector(n_features=n_features, **kwargs)
        X_sel = selector.fit_transform(X, y, feature_names)
        return X_sel, selector.get_result(feature_names)
    elif method == 'sfs':
        selector = SequentialForwardSelector(n_features=n_features, **kwargs)
        X_sel = selector.fit_transform(X, y, feature_names)
        return X_sel, selector.get_result(feature_names)
    elif method == 'pipeline':
        pipeline = FeatureSelectionPipeline(
            ig_top_k=kwargs.get('ig_top_k', 500),
            sfs_n_features=n_features,
            **{k: v for k, v in kwargs.items() if k != 'ig_top_k'}
        )
        X_sel = pipeline.fit_transform(X, y, feature_names)
        if pipeline.sfs_selector:
            return X_sel, pipeline.sfs_selector.get_result()
        return X_sel, pipeline.ig_selector.get_result(feature_names)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'information_gain', 'sfs', or 'pipeline'.")
