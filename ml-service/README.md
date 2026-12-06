# SpamShield ML Service

Flask-based REST API for SMS spam detection and URL threat intelligence.

## Features

- SMS spam classification using trained ML model
- URL extraction from messages
- PhishTank API integration for URL threat checking
- RESTful API with JSON responses
- CORS enabled for frontend integration
- Comprehensive error handling
- Request validation

## Prerequisites

- Python 3.8+
- Trained ML models in `../models/` directory
- PhishTank API key (optional, for URL checking)

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Configure environment variables:**
```bash
cp .env.example .env
# Edit .env and add your PhishTank API key
```

3. **Ensure models are trained:**
```bash
cd ..
python3 train_model.py
```

## Running the Service

### Development Mode
```bash
python3 app.py
```

Server starts on `http://localhost:5000`

### Production Mode
```bash
export FLASK_ENV=production
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

## API Endpoints

### 1. Health Check
**GET** `/health`

Check service status and model availability.

**Response:**
```json
{
  "status": "healthy",
  "models_loaded": true,
  "timestamp": "2026-11-19T12:00:00"
}
```

### 2. Predict Spam
**POST** `/predict`

Classify SMS message as spam or ham.

**Request:**
```json
{
  "message": "WINNER! You have won $1000! Call now!",
  "check_urls": true
}
```

**Response:**
```json
{
  "success": true,
  "data": {
    "prediction": "SPAM",
    "confidence": 0.98,
    "spam_probability": 0.98,
    "ham_probability": 0.02,
    "urls_found": [],
    "url_threats": []
  }
}
```

### 3. Check URL
**POST** `/check-url`

Check single URL against PhishTank.

**Request:**
```json
{
  "url": "http://suspicious-site.com"
}
```

**Response:**
```json
{
  "success": true,
  "data": {
    "url": "http://suspicious-site.com",
    "status": "checked",
    "is_phishing": false,
    "verified": true
  }
}
```

## Testing

Run the test suite:

```bash
# Start the server first
python3 app.py

# In another terminal
python3 test_api.py
```

## Error Handling

All endpoints return consistent error responses:

```json
{
  "success": false,
  "error": "Error message here"
}
```

HTTP Status Codes:
- `200`: Success
- `400`: Bad request (validation error)
- `404`: Endpoint not found
- `500`: Internal server error
- `503`: Service unavailable (models not loaded)

## Configuration

Environment variables in `.env`:

- `FLASK_ENV`: development or production
- `PORT`: Server port (default: 5000)
- `PHISHTANK_API_KEY`: PhishTank API key for URL checking
- `CHECK_URLS`: Enable/disable URL checking (default: true)

## PhishTank API Setup

1. Register at: https://www.phishtank.com/api_register.php
2. Get your API key
3. Add to `.env` file:
   ```
   PHISHTANK_API_KEY=your_key_here
   ```

## Integration with Backend

Node.js/Express example:

```javascript
const axios = require('axios');

async function checkSpam(message) {
  const response = await axios.post('http://localhost:5000/predict', {
    message: message,
    check_urls: true
  });
  
  return response.data;
}
```

## Deployment

### Using Docker

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]
```

### Using Railway/Render

1. Connect GitHub repository
2. Set environment variables
3. Deploy with build command: `pip install -r requirements.txt`
4. Start command: `gunicorn -w 4 -b 0.0.0.0:$PORT app:app`

## Performance

- Average prediction time: ~50ms
- Supports concurrent requests
- Recommend using gunicorn with 4+ workers for production

## Security Notes

- API key stored in environment variables
- Request size limited to 16KB
- Message length limited to 1000 characters
- URL checking limited to 5 URLs per request
- CORS configured (update for production)

## Troubleshooting

**Models not loading:**
```
ERROR: Model files not found
```
Solution: Run `python3 train_model.py` in parent directory

**PhishTank timeout:**
```
"status": "timeout"
```
Solution: Normal for free tier, increase timeout or disable URL checking

**Import errors:**
```
ModuleNotFoundError: No module named 'preprocessing'
```
Solution: Ensure parent directory is in Python path

## License

Educational/Portfolio Project
