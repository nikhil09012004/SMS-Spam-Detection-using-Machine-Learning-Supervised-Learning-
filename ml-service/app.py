# -*- coding: utf-8 -*-
"""
SpamShield ML Service
Flask API for SMS spam detection and URL threat intelligence
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import os
import sys
import re
import requests
from dotenv import load_dotenv
import logging
from datetime import datetime

# Add parent directory to path to import preprocessing module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing import TextPreprocessor

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024  # 16KB max request size
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
PHISHTANK_API_KEY = os.getenv('PHISHTANK_API_KEY', '')

# Global variables for loaded models
pipeline = None
preprocessor = None


def load_models():
    """
    Load trained ML models and preprocessor at startup
    """
    global pipeline, preprocessor
    
    try:
        logger.info("Loading ML models...")
        
        # Load complete pipeline
        pipeline_path = os.path.join(MODELS_DIR, 'spam_classifier_pipeline.pkl')
        with open(pipeline_path, 'rb') as f:
            pipeline = pickle.load(f)
        logger.info("Loaded spam classifier pipeline")
        
        # Load preprocessor
        preprocessor_path = os.path.join(MODELS_DIR, 'text_preprocessor.pkl')
        with open(preprocessor_path, 'rb') as f:
            preprocessor = pickle.load(f)
        logger.info("Loaded text preprocessor")
        
        logger.info("All models loaded successfully!")
        return True
        
    except FileNotFoundError as e:
        logger.error("Model files not found. Please train the model first.")
        logger.error("Run: python3 train_model.py")
        logger.error(str(e))
        return False
    except Exception as e:
        logger.error("Error loading models: {}".format(str(e)))
        return False


def extract_urls(text):
    """
    Extract URLs from text message
    
    Args:
        text (str): SMS message text
        
    Returns:
        list: List of URLs found in text
    """
    # URL pattern matching
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    url_pattern_no_protocol = r'www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    
    urls = []
    
    # Find URLs with http/https
    urls.extend(re.findall(url_pattern, text))
    
    # Find URLs starting with www
    www_urls = re.findall(url_pattern_no_protocol, text)
    urls.extend(['http://' + url for url in www_urls])
    
    return urls


def check_phishtank(url):
    """
    Check URL against PhishTank API
    
    Args:
        url (str): URL to check
        
    Returns:
        dict: Threat intelligence result
    """
    if not PHISHTANK_API_KEY:
        return {
            'url': url,
            'status': 'not_checked',
            'reason': 'PhishTank API key not configured',
            'is_phishing': None
        }
    
    try:
        # PhishTank API endpoint
        api_url = 'http://checkurl.phishtank.com/checkurl/'
        
        # Prepare request
        data = {
            'url': url,
            'format': 'json',
            'app_key': PHISHTANK_API_KEY
        }
        
        # Make request with timeout
        response = requests.post(api_url, data=data, timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            
            return {
                'url': url,
                'status': 'checked',
                'is_phishing': result.get('results', {}).get('in_database', False),
                'verified': result.get('results', {}).get('verified', False),
                'phishtank_id': result.get('results', {}).get('phish_id', None)
            }
        else:
            return {
                'url': url,
                'status': 'error',
                'reason': 'PhishTank API returned status {}'.format(response.status_code),
                'is_phishing': None
            }
            
    except requests.Timeout:
        return {
            'url': url,
            'status': 'timeout',
            'reason': 'PhishTank API timeout',
            'is_phishing': None
        }
    except Exception as e:
        logger.error("PhishTank check error: {}".format(str(e)))
        return {
            'url': url,
            'status': 'error',
            'reason': str(e),
            'is_phishing': None
        }


@app.route('/')
def home():
    """
    API home endpoint
    """
    return jsonify({
        'service': 'SpamShield ML Service',
        'version': '1.0.0',
        'status': 'running',
        'endpoints': {
            'health': '/health',
            'predict': '/predict (POST)',
            'check_url': '/check-url (POST)'
        }
    })


@app.route('/health')
def health():
    """
    Health check endpoint
    """
    models_loaded = pipeline is not None and preprocessor is not None
    
    return jsonify({
        'status': 'healthy' if models_loaded else 'models_not_loaded',
        'models_loaded': models_loaded,
        'timestamp': datetime.utcnow().isoformat()
    }), 200 if models_loaded else 503


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict if SMS message is spam or ham
    
    Expected JSON:
    {
        "message": "Your SMS message text here"
    }
    
    Returns:
    {
        "success": true,
        "data": {
            "prediction": "SPAM" or "HAM",
            "confidence": 0.95,
            "spam_probability": 0.95,
            "ham_probability": 0.05,
            "urls_found": [...],
            "url_threats": [...]
        }
    }
    """
    try:
        # Validate request
        if not request.json:
            return jsonify({
                'success': False,
                'error': 'Request must be JSON'
            }), 400
        
        message = request.json.get('message', '')
        
        if not message or not message.strip():
            return jsonify({
                'success': False,
                'error': 'Message text is required'
            }), 400
        
        if len(message) > 1000:
            return jsonify({
                'success': False,
                'error': 'Message too long (max 1000 characters)'
            }), 400
        
        # Check if models are loaded
        if pipeline is None or preprocessor is None:
            return jsonify({
                'success': False,
                'error': 'ML models not loaded. Please train models first.'
            }), 503
        
        # Preprocess message
        logger.info("Processing message: {}...".format(message[:50]))
        processed_message = preprocessor.transform(message)
        
        if not processed_message or not processed_message.strip():
            # Empty after preprocessing, likely ham
            return jsonify({
                'success': True,
                'data': {
                    'prediction': 'HAM',
                    'confidence': 0.85,
                    'spam_probability': 0.15,
                    'ham_probability': 0.85,
                    'urls_found': [],
                    'url_threats': [],
                    'note': 'Message appears benign after preprocessing'
                }
            })
        
        # Make prediction
        prediction = pipeline.predict([processed_message])[0]
        probabilities = pipeline.predict_proba([processed_message])[0]
        
        # Extract URLs
        urls = extract_urls(message)
        url_threats = []
        
        # Check URLs if requested
        check_urls = request.json.get('check_urls', True)
        if check_urls and urls:
            logger.info("Checking {} URLs...".format(len(urls)))
            for url in urls[:5]:  # Limit to 5 URLs
                threat_result = check_phishtank(url)
                url_threats.append(threat_result)
        
        # Prepare response
        result = {
            'prediction': 'SPAM' if prediction == 1 else 'HAM',
            'confidence': float(max(probabilities)),
            'spam_probability': float(probabilities[1]),
            'ham_probability': float(probabilities[0]),
            'urls_found': urls,
            'url_threats': url_threats
        }
        
        logger.info("Prediction: {} (confidence: {:.2f})".format(
            result['prediction'], result['confidence']
        ))
        
        return jsonify({
            'success': True,
            'data': result
        })
        
    except Exception as e:
        logger.error("Prediction error: {}".format(str(e)))
        return jsonify({
            'success': False,
            'error': 'Internal server error',
            'message': str(e)
        }), 500


@app.route('/check-url', methods=['POST'])
def check_url():
    """
    Check single URL against PhishTank
    
    Expected JSON:
    {
        "url": "http://example.com"
    }
    """
    try:
        if not request.json:
            return jsonify({
                'success': False,
                'error': 'Request must be JSON'
            }), 400
        
        url = request.json.get('url', '')
        
        if not url:
            return jsonify({
                'success': False,
                'error': 'URL is required'
            }), 400
        
        # Check URL
        result = check_phishtank(url)
        
        return jsonify({
            'success': True,
            'data': result
        })
        
    except Exception as e:
        logger.error("URL check error: {}".format(str(e)))
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404


@app.errorhandler(500)
def internal_error(e):
    """Handle 500 errors"""
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500


if __name__ == '__main__':
    # Load models at startup
    models_loaded = load_models()
    
    if not models_loaded:
        logger.warning("Starting server without models loaded!")
        logger.warning("Train models first: python3 train_model.py")
    
    # Start Flask server
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_ENV') == 'development'
    
    logger.info("Starting SpamShield ML Service on port {}...".format(port))
    app.run(host='0.0.0.0', port=port, debug=debug)
