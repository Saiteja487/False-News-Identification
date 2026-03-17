"""
Database models and operations for Fake News Detection.
Uses SQLAlchemy with SQLite for persistent storage.
"""

import os
from datetime import datetime
from typing import List, Optional, Dict, Any
from pathlib import Path

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, JSON, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

# Base for SQLAlchemy models
Base = declarative_base()


class Prediction(Base):
    """Model for storing prediction history."""
    
    __tablename__ = 'predictions'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    text = Column(Text, nullable=False)
    preprocessed_text = Column(Text, nullable=True)
    prediction = Column(Integer, nullable=False)  # 0 = Real, 1 = Fake
    prediction_label = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    model_used = Column(String(100), nullable=False)
    explanation = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    source = Column(String(50), default='manual')  # manual, csv, url
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'id': self.id,
            'text': self.text,
            'prediction': self.prediction,
            'prediction_label': self.prediction_label,
            'confidence': self.confidence,
            'model_used': self.model_used,
            'explanation': self.explanation,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'source': self.source
        }


class ModelMetric(Base):
    """Model for storing model evaluation metrics."""
    
    __tablename__ = 'model_metrics'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(100), nullable=False)
    accuracy = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    f1_score = Column(Float, nullable=False)
    roc_auc = Column(Float, nullable=True)
    confusion_matrix = Column(JSON, nullable=True)
    training_samples = Column(Integer, nullable=True)
    test_samples = Column(Integer, nullable=True)
    feature_type = Column(String(50), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    is_active = Column(Boolean, default=False)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'id': self.id,
            'model_name': self.model_name,
            'accuracy': self.accuracy,
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1_score,
            'roc_auc': self.roc_auc,
            'confusion_matrix': self.confusion_matrix,
            'training_samples': self.training_samples,
            'test_samples': self.test_samples,
            'feature_type': self.feature_type,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'is_active': self.is_active
        }


class FeedbackLog(Base):
    """Model for storing user feedback on predictions."""
    
    __tablename__ = 'feedback_logs'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(Integer, nullable=False)
    user_label = Column(Integer, nullable=False)  # User's correction
    comments = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'id': self.id,
            'prediction_id': self.prediction_id,
            'user_label': self.user_label,
            'comments': self.comments,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class Database:
    """Database manager for the application."""
    
    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize database connection.
        
        Args:
            db_path: Path to SQLite database file
        """
        if db_path is None:
            # Default path
            base_dir = Path(__file__).parent.parent.parent
            db_path = str(base_dir / "data" / "fake_news_detector.db")
        
        # Ensure directory exists
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Create engine
        self.engine = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            echo=False
        )
        
        # Create tables
        Base.metadata.create_all(self.engine)
        
        # Session factory
        self.SessionLocal = sessionmaker(bind=self.engine)
    
    def get_session(self) -> Session:
        """Get a new database session."""
        return self.SessionLocal()
    
    # Prediction operations
    def save_prediction(
        self,
        text: str,
        prediction: int,
        prediction_label: str,
        confidence: float,
        model_used: str,
        preprocessed_text: Optional[str] = None,
        explanation: Optional[Dict] = None,
        source: str = 'manual'
    ) -> Prediction:
        """
        Save a prediction to the database.
        
        Args:
            text: Original input text
            prediction: Prediction value (0 or 1)
            prediction_label: Label string
            confidence: Confidence score
            model_used: Name of model used
            preprocessed_text: Preprocessed version of text
            explanation: Explanation data
            source: Source of input
            
        Returns:
            Saved Prediction object
        """
        session = self.get_session()
        try:
            pred = Prediction(
                text=text,
                preprocessed_text=preprocessed_text,
                prediction=prediction,
                prediction_label=prediction_label,
                confidence=confidence,
                model_used=model_used,
                explanation=explanation,
                source=source
            )
            session.add(pred)
            session.commit()
            session.refresh(pred)
            return pred
        finally:
            session.close()
    
    def get_prediction(self, prediction_id: int) -> Optional[Prediction]:
        """Get prediction by ID."""
        session = self.get_session()
        try:
            return session.query(Prediction).filter(
                Prediction.id == prediction_id
            ).first()
        finally:
            session.close()
    
    def get_predictions(
        self,
        limit: int = 100,
        offset: int = 0,
        model_filter: Optional[str] = None
    ) -> List[Prediction]:
        """
        Get prediction history.
        
        Args:
            limit: Maximum number of results
            offset: Offset for pagination
            model_filter: Filter by model name
            
        Returns:
            List of Prediction objects
        """
        session = self.get_session()
        try:
            query = session.query(Prediction)
            
            if model_filter:
                query = query.filter(Prediction.model_used == model_filter)
            
            return query.order_by(
                Prediction.created_at.desc()
            ).offset(offset).limit(limit).all()
        finally:
            session.close()
    
    def get_prediction_stats(self) -> Dict[str, Any]:
        """Get prediction statistics."""
        session = self.get_session()
        try:
            total = session.query(Prediction).count()
            fake = session.query(Prediction).filter(
                Prediction.prediction == 1
            ).count()
            real = session.query(Prediction).filter(
                Prediction.prediction == 0
            ).count()
            disputed = session.query(Prediction).filter(
                Prediction.prediction == 2
            ).count()
            
            return {
                'total_predictions': total,
                'fake_count': fake,
                'real_count': real,
                'disputed_count': disputed,
                'fake_percentage': (fake / total * 100) if total > 0 else 0
            }
        finally:
            session.close()
    
    def delete_prediction(self, prediction_id: int) -> bool:
        """Delete a prediction."""
        session = self.get_session()
        try:
            pred = session.query(Prediction).filter(
                Prediction.id == prediction_id
            ).first()
            if pred:
                session.delete(pred)
                session.commit()
                return True
            return False
        finally:
            session.close()
    
    # Model metrics operations
    def save_model_metrics(
        self,
        model_name: str,
        accuracy: float,
        precision: float,
        recall: float,
        f1_score: float,
        roc_auc: Optional[float] = None,
        confusion_matrix: Optional[List] = None,
        training_samples: Optional[int] = None,
        test_samples: Optional[int] = None,
        feature_type: Optional[str] = None,
        is_active: bool = False
    ) -> ModelMetric:
        """Save model evaluation metrics."""
        session = self.get_session()
        try:
            metric = ModelMetric(
                model_name=model_name,
                accuracy=accuracy,
                precision=precision,
                recall=recall,
                f1_score=f1_score,
                roc_auc=roc_auc,
                confusion_matrix=confusion_matrix,
                training_samples=training_samples,
                test_samples=test_samples,
                feature_type=feature_type,
                is_active=is_active
            )
            session.add(metric)
            session.commit()
            session.refresh(metric)
            return metric
        finally:
            session.close()
    
    def get_model_metrics(
        self,
        model_name: Optional[str] = None,
        active_only: bool = False
    ) -> List[ModelMetric]:
        """Get model metrics."""
        session = self.get_session()
        try:
            query = session.query(ModelMetric)
            
            if model_name:
                query = query.filter(ModelMetric.model_name == model_name)
            
            if active_only:
                query = query.filter(ModelMetric.is_active == True)
            
            return query.order_by(
                ModelMetric.created_at.desc()
            ).all()
        finally:
            session.close()
    
    def set_active_model(self, model_name: str) -> bool:
        """Set a model as active (deactivate others)."""
        session = self.get_session()
        try:
            # Deactivate all
            session.query(ModelMetric).update({'is_active': False})
            
            # Activate specified model
            latest = session.query(ModelMetric).filter(
                ModelMetric.model_name == model_name
            ).order_by(ModelMetric.created_at.desc()).first()
            
            if latest:
                latest.is_active = True
                session.commit()
                return True
            return False
        finally:
            session.close()
    
    # Feedback operations
    def save_feedback(
        self,
        prediction_id: int,
        user_label: int,
        comments: Optional[str] = None
    ) -> FeedbackLog:
        """Save user feedback on a prediction."""
        session = self.get_session()
        try:
            feedback = FeedbackLog(
                prediction_id=prediction_id,
                user_label=user_label,
                comments=comments
            )
            session.add(feedback)
            session.commit()
            session.refresh(feedback)
            return feedback
        finally:
            session.close()
    
    def get_feedback(self, prediction_id: int) -> List[FeedbackLog]:
        """Get feedback for a prediction."""
        session = self.get_session()
        try:
            return session.query(FeedbackLog).filter(
                FeedbackLog.prediction_id == prediction_id
            ).all()
        finally:
            session.close()
    
    def clear_all_predictions(self) -> int:
        """Clear all predictions (for testing)."""
        session = self.get_session()
        try:
            count = session.query(Prediction).delete()
            session.commit()
            return count
        finally:
            session.close()


# Global database instance
_db: Optional[Database] = None


def get_database(db_path: Optional[str] = None) -> Database:
    """Get or create database instance."""
    global _db
    if _db is None:
        _db = Database(db_path)
    return _db


def init_database(db_path: Optional[str] = None) -> Database:
    """Initialize database (reset global instance)."""
    global _db
    _db = Database(db_path)
    return _db


if __name__ == "__main__":
    # Test database operations
    print("=" * 60)
    print("Database Operations Test")
    print("=" * 60)
    
    db = get_database()
    
    # Test saving prediction
    pred = db.save_prediction(
        text="This is a test news article about politics.",
        prediction=0,
        prediction_label="REAL",
        confidence=0.85,
        model_used="logistic_regression",
        explanation={'words': [('politics', 0.5), ('article', 0.3)]}
    )
    print(f"Saved prediction: {pred.to_dict()}")
    
    # Test getting predictions
    predictions = db.get_predictions(limit=10)
    print(f"Total predictions: {len(predictions)}")
    
    # Test stats
    stats = db.get_prediction_stats()
    print(f"Stats: {stats}")
    
    # Test saving metrics
    metric = db.save_model_metrics(
        model_name="logistic_regression",
        accuracy=0.94,
        precision=0.93,
        recall=0.95,
        f1_score=0.94,
        roc_auc=0.97
    )
    print(f"Saved metric: {metric.to_dict()}")
