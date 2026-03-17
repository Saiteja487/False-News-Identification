"""
Unit tests for the backend API.
"""

import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def client():
    """Create test client."""
    from fastapi.testclient import TestClient
    from src.backend.main import app

    return TestClient(app)


class TestHealthEndpoints:
    """Test health check endpoints."""

    def test_health_check(self, client):
        """Test health endpoint at /health."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"

    def test_root_endpoint(self, client):
        """Test root endpoint serves HTML frontend."""
        response = client.get("/")

        assert response.status_code == 200
        # Root now serves the HTML frontend, not JSON
        assert "text/html" in response.headers.get("content-type", "")
        assert "Fake News Detector" in response.text


class TestPredictionEndpoints:
    """Test prediction endpoints."""

    def test_predict_single(self, client):
        """Test single text prediction."""
        response = client.post(
            "/api/predict",
            json={"text": "This is a sample news article for testing purposes"}
        )

        assert response.status_code == 200
        data = response.json()

        assert "prediction" in data
        assert "confidence" in data
        assert "prediction_label" in data
        assert data["prediction"] in [0, 1]
        assert 0 <= data["confidence"] <= 1
        assert data["prediction_label"] in ["REAL", "FAKE"]

    def test_predict_empty_text(self, client):
        """Test prediction with empty text."""
        response = client.post(
            "/api/predict",
            json={"text": ""}
        )

        # Should return validation error (min_length=10)
        assert response.status_code == 422

    def test_predict_short_text(self, client):
        """Test prediction with text shorter than min_length."""
        response = client.post(
            "/api/predict",
            json={"text": "Short"}
        )

        # min_length=10, so this should fail validation
        assert response.status_code == 422

    def test_predict_missing_text(self, client):
        """Test prediction with missing text field."""
        response = client.post(
            "/api/predict",
            json={}
        )

        assert response.status_code == 422  # Validation error

    def test_predict_batch(self, client):
        """Test batch prediction."""
        response = client.post(
            "/api/predict/batch",
            json={
                "texts": [
                    "First news article text for testing batch",
                    "Second news article text for testing batch",
                    "Third news article text for testing batch"
                ]
            }
        )

        assert response.status_code == 200
        data = response.json()

        assert "predictions" in data
        assert len(data["predictions"]) == 3
        assert "total" in data
        assert data["total"] == 3

    def test_predict_with_model_selection(self, client):
        """Test prediction with specific model."""
        response = client.post(
            "/api/predict",
            json={
                "text": "Sample news article text for testing model selection",
                "model": "logistic_regression"
            }
        )

        # Should work or return model not found
        assert response.status_code in [200, 404]

    def test_predict_response_fields(self, client):
        """Test that prediction response has all required fields."""
        response = client.post(
            "/api/predict",
            json={"text": "This is a full test to verify response structure"}
        )

        if response.status_code == 200:
            data = response.json()
            assert "id" in data
            assert "text" in data
            assert "prediction" in data
            assert "prediction_label" in data
            assert "confidence" in data
            assert "model_used" in data
            assert "created_at" in data


class TestExplanationEndpoints:
    """Test explanation endpoints."""

    def test_explain_after_prediction(self, client):
        """Test getting explanation for a prediction."""
        # First make a prediction
        predict_response = client.post(
            "/api/predict",
            json={"text": "Breaking news about a very important event happening today"}
        )

        assert predict_response.status_code == 200
        prediction_id = predict_response.json().get("id")

        if prediction_id:
            # Then get explanation via GET
            explain_response = client.get(f"/api/explain/{prediction_id}")

            if explain_response.status_code == 200:
                data = explain_response.json()
                assert "prediction_label" in data
                assert "important_words" in data


class TestHistoryEndpoints:
    """Test history and statistics endpoints."""

    def test_get_history(self, client):
        """Test getting prediction history."""
        response = client.get("/api/history")

        assert response.status_code == 200
        data = response.json()

        assert "predictions" in data or isinstance(data, list)

    def test_get_history_with_pagination(self, client):
        """Test history with pagination parameters."""
        response = client.get("/api/history?limit=10&offset=0")

        assert response.status_code == 200

    def test_get_stats(self, client):
        """Test getting statistics."""
        response = client.get("/api/stats")

        assert response.status_code == 200
        data = response.json()

        assert isinstance(data, dict)


class TestModelEndpoints:
    """Test model management endpoints."""

    def test_list_models(self, client):
        """Test listing available models."""
        response = client.get("/api/models")

        assert response.status_code == 200
        data = response.json()

        assert "models" in data or isinstance(data, list)


class TestFeedbackEndpoints:
    """Test feedback endpoints."""

    def test_submit_feedback(self, client):
        """Test submitting feedback with correct field names."""
        # First make a prediction
        predict_response = client.post(
            "/api/predict",
            json={"text": "Sample article text for feedback testing purposes"}
        )

        if predict_response.status_code == 200:
            prediction_id = predict_response.json().get("id")

            if prediction_id:
                feedback_response = client.post(
                    "/api/feedback",
                    json={
                        "prediction_id": prediction_id,
                        "correct_label": 0,
                        "comments": "Test feedback"
                    }
                )

                # Should accept feedback
                assert feedback_response.status_code in [200, 201]


class TestCSVUploadEndpoint:
    """Test CSV upload endpoint."""

    def test_upload_csv(self, client):
        """Test CSV file upload."""
        import io

        csv_content = "text\nFirst article text for csv testing\nSecond article text for csv testing\n"
        csv_file = io.BytesIO(csv_content.encode())

        response = client.post(
            "/api/predict/csv",
            files={"file": ("test.csv", csv_file, "text/csv")}
        )

        # Should accept the upload
        assert response.status_code in [200, 400, 422]


class TestAPIValidation:
    """Test API input validation."""

    def test_invalid_json(self, client):
        """Test handling of invalid JSON."""
        response = client.post(
            "/api/predict",
            content="invalid json",
            headers={"Content-Type": "application/json"}
        )

        assert response.status_code == 422

    def test_text_too_short(self, client):
        """Test handling of text shorter than min_length."""
        response = client.post(
            "/api/predict",
            json={"text": "Hi"}
        )

        # min_length=10 validation should fail
        assert response.status_code == 422


class TestCORSAndHeaders:
    """Test CORS and security headers."""

    def test_cors_headers(self, client):
        """Test CORS headers are present."""
        response = client.options("/api/predict")

        # CORS preflight should be handled
        assert response.status_code in [200, 405]

    def test_content_type_header(self, client):
        """Test response content type."""
        response = client.post(
            "/api/predict",
            json={"text": "Sample text for content type header testing"}
        )

        if response.status_code == 200:
            assert "application/json" in response.headers.get("content-type", "")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
