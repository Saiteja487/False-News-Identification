# API Documentation

## Advanced Techniques for False News Identification - REST API

This document provides comprehensive documentation for all REST API endpoints.

## Base URL

```
http://localhost:8000/api
```

## Authentication

Currently, the API does not require authentication. For production deployments, implement JWT or API key authentication.

---

## Endpoints

### Health Check

#### GET /api/health

Check if the API is running and healthy.

**Response:**
```json
{
    "status": "healthy",
    "timestamp": "2024-01-15T10:30:00Z",
    "version": "1.0.0"
}
```

---

### Predictions

#### POST /api/predict

Analyze a single text for fake news detection.

**Request Body:**
```json
{
    "text": "string (required) - The news article text to analyze",
    "model": "string (optional) - Model to use: 'ensemble', 'logistic_regression', 'random_forest', 'lstm', 'bert'"
}
```

**Response:**
```json
{
    "id": "uuid - Unique prediction ID",
    "prediction": 0,
    "label": "Real",
    "confidence": 0.85,
    "model_used": "ensemble",
    "timestamp": "2024-01-15T10:30:00Z"
}
```

**Status Codes:**
- `200 OK` - Successful prediction
- `400 Bad Request` - Invalid or empty text
- `422 Unprocessable Entity` - Validation error
- `500 Internal Server Error` - Model error

---

#### POST /api/predict/batch

Analyze multiple texts in a single request.

**Request Body:**
```json
{
    "texts": [
        "First news article text",
        "Second news article text",
        "Third news article text"
    ],
    "model": "string (optional)"
}
```

**Response:**
```json
{
    "predictions": [
        {
            "id": "uuid",
            "text": "First news article...",
            "prediction": 1,
            "label": "Fake",
            "confidence": 0.92
        },
        ...
    ],
    "total": 3,
    "processing_time": 1.234
}
```

---

#### POST /api/predict/csv

Upload a CSV file for batch analysis.

**Request:**
- Content-Type: `multipart/form-data`
- File parameter: `file`
- CSV must have a `text` column

**Example CSV:**
```csv
text
"First article to analyze"
"Second article to analyze"
```

**Response:**
```json
{
    "predictions": [...],
    "total": 2,
    "filename": "upload.csv",
    "processing_time": 2.5
}
```

---

### Explanations

#### GET /api/explain/{prediction_id}

Get explanation for a specific prediction.

**Path Parameters:**
- `prediction_id` - UUID of the prediction

**Query Parameters:**
- `method` (optional) - Explanation method: `shap`, `lime`, `simple`, `auto`

**Response:**
```json
{
    "prediction_id": "uuid",
    "text": "Original text...",
    "prediction": 1,
    "label": "Fake",
    "confidence": 0.89,
    "method": "shap",
    "word_importance": {
        "shocking": 0.45,
        "breaking": 0.32,
        "unbelievable": 0.28,
        "news": -0.15,
        "report": -0.22
    },
    "highlighted_text": "<span style='background: rgba(255,0,0,0.45)'>shocking</span>...",
    "top_features": [
        {"word": "shocking", "importance": 0.45, "direction": "fake"},
        {"word": "breaking", "importance": 0.32, "direction": "fake"},
        {"word": "report", "importance": 0.22, "direction": "real"}
    ]
}
```

---

#### POST /api/explain

Get inline explanation without saving prediction.

**Request Body:**
```json
{
    "text": "News article text",
    "method": "lime"
}
```

**Response:** Same as GET /api/explain/{id}

---

### History

#### GET /api/history

Retrieve prediction history.

**Query Parameters:**
- `limit` (optional, default: 50) - Maximum results to return
- `offset` (optional, default: 0) - Number of results to skip
- `label` (optional) - Filter by label: `fake`, `real`
- `start_date` (optional) - Filter by start date (ISO format)
- `end_date` (optional) - Filter by end date (ISO format)

**Response:**
```json
{
    "predictions": [
        {
            "id": "uuid",
            "text": "Article text...",
            "prediction": 0,
            "label": "Real",
            "confidence": 0.78,
            "model_used": "ensemble",
            "created_at": "2024-01-15T10:30:00Z"
        },
        ...
    ],
    "total": 150,
    "limit": 50,
    "offset": 0
}
```

---

#### GET /api/history/{prediction_id}

Get details of a specific prediction.

**Response:**
```json
{
    "id": "uuid",
    "text": "Full article text...",
    "prediction": 1,
    "label": "Fake",
    "confidence": 0.91,
    "model_used": "bert",
    "created_at": "2024-01-15T10:30:00Z",
    "explanation": {...}
}
```

---

#### DELETE /api/history/{prediction_id}

Delete a prediction from history.

**Response:**
```json
{
    "message": "Prediction deleted successfully"
}
```

---

### Statistics

#### GET /api/stats

Get overall statistics.

**Response:**
```json
{
    "total_predictions": 1250,
    "fake_count": 520,
    "real_count": 730,
    "fake_percentage": 41.6,
    "average_confidence": 0.84,
    "predictions_today": 45,
    "predictions_this_week": 312,
    "model_usage": {
        "ensemble": 800,
        "bert": 300,
        "lstm": 150
    },
    "daily_stats": [
        {"date": "2024-01-15", "total": 45, "fake": 18, "real": 27},
        {"date": "2024-01-14", "total": 52, "fake": 24, "real": 28},
        ...
    ]
}
```

---

### Models

#### GET /api/models

List available models.

**Response:**
```json
{
    "models": [
        {
            "name": "ensemble",
            "display_name": "Ensemble (Recommended)",
            "type": "classical",
            "accuracy": 0.94,
            "is_default": true
        },
        {
            "name": "bert",
            "display_name": "BERT Transformer",
            "type": "transformer",
            "accuracy": 0.96,
            "is_default": false
        },
        ...
    ],
    "default_model": "ensemble"
}
```

---

#### GET /api/models/{model_name}

Get details about a specific model.

**Response:**
```json
{
    "name": "bert",
    "display_name": "BERT Transformer",
    "type": "transformer",
    "description": "Fine-tuned BERT model for fake news detection",
    "metrics": {
        "accuracy": 0.96,
        "precision": 0.95,
        "recall": 0.97,
        "f1_score": 0.96
    },
    "training_info": {
        "dataset": "Kaggle Fake News",
        "samples": 44898,
        "trained_at": "2024-01-10T08:00:00Z"
    }
}
```

---

### Feedback

#### POST /api/feedback

Submit feedback on a prediction.

**Request Body:**
```json
{
    "prediction_id": "uuid",
    "correct_label": 0,
    "comment": "This article is actually from a reputable source"
}
```

**Response:**
```json
{
    "message": "Feedback submitted successfully",
    "feedback_id": "uuid"
}
```

---

#### GET /api/feedback

Get feedback summary (admin only).

**Response:**
```json
{
    "total_feedback": 125,
    "corrections": 23,
    "accuracy_after_feedback": 0.82,
    "recent_feedback": [...]
}
```

---

## Error Responses

All errors follow this format:

```json
{
    "error": true,
    "message": "Description of the error",
    "code": "ERROR_CODE",
    "details": {}
}
```

### Common Error Codes

| Code | HTTP Status | Description |
|------|-------------|-------------|
| `VALIDATION_ERROR` | 422 | Invalid request data |
| `NOT_FOUND` | 404 | Resource not found |
| `MODEL_ERROR` | 500 | Model prediction failed |
| `FILE_ERROR` | 400 | Invalid file upload |
| `RATE_LIMIT` | 429 | Too many requests |

---

## Rate Limiting

- Default: 100 requests per minute per IP
- Batch endpoints: 10 requests per minute
- CSV upload: 5 requests per minute

---

## Examples

### Python

```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/api/predict",
    json={"text": "Breaking news article text here..."}
)
result = response.json()
print(f"Prediction: {result['label']} ({result['confidence']:.2%})")

# Get explanation
explain_response = requests.get(
    f"http://localhost:8000/api/explain/{result['id']}"
)
explanation = explain_response.json()
print(f"Top words: {explanation['word_importance']}")
```

### JavaScript

```javascript
// Single prediction
const response = await fetch('http://localhost:8000/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text: 'News article text...' })
});
const result = await response.json();
console.log(`Prediction: ${result.label} (${(result.confidence * 100).toFixed(1)}%)`);
```

### cURL

```bash
# Health check
curl http://localhost:8000/api/health

# Single prediction
curl -X POST http://localhost:8000/api/predict \
    -H "Content-Type: application/json" \
    -d '{"text": "News article to analyze..."}'

# Batch prediction
curl -X POST http://localhost:8000/api/predict/batch \
    -H "Content-Type: application/json" \
    -d '{"texts": ["Article 1", "Article 2"]}'

# Upload CSV
curl -X POST http://localhost:8000/api/predict/csv \
    -F "file=@articles.csv"
```

---

## WebSocket API (Future)

Real-time updates will be available via WebSocket at:

```
ws://localhost:8000/ws
```

---

## OpenAPI/Swagger

Interactive API documentation is available at:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- OpenAPI JSON: `http://localhost:8000/openapi.json`
