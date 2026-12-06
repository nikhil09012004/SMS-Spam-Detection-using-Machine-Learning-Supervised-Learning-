# -*- coding: utf-8 -*-
"""
Test script for SpamShield ML Service API
"""

import requests
import json

BASE_URL = 'http://localhost:5000'


def test_health():
    """Test health endpoint"""
    print("\n" + "="*60)
    print("Testing /health endpoint")
    print("="*60)
    
    response = requests.get("{}/health".format(BASE_URL))
    print("Status Code: {}".format(response.status_code))
    print("Response: {}".format(json.dumps(response.json(), indent=2)))


def test_predict(message, check_urls=True):
    """Test prediction endpoint"""
    print("\n" + "="*60)
    print("Testing /predict endpoint")
    print("="*60)
    print("Message: {}".format(message))
    
    data = {
        'message': message,
        'check_urls': check_urls
    }
    
    response = requests.post(
        "{}/predict".format(BASE_URL),
        json=data,
        headers={'Content-Type': 'application/json'}
    )
    
    print("Status Code: {}".format(response.status_code))
    print("Response: {}".format(json.dumps(response.json(), indent=2)))


def test_check_url(url):
    """Test URL checking endpoint"""
    print("\n" + "="*60)
    print("Testing /check-url endpoint")
    print("="*60)
    print("URL: {}".format(url))
    
    data = {'url': url}
    
    response = requests.post(
        "{}/check-url".format(BASE_URL),
        json=data,
        headers={'Content-Type': 'application/json'}
    )
    
    print("Status Code: {}".format(response.status_code))
    print("Response: {}".format(json.dumps(response.json(), indent=2)))


def run_tests():
    """Run all API tests"""
    print("="*60)
    print("SPAMSHIELD ML SERVICE API TESTS")
    print("="*60)
    
    try:
        # Test health check
        test_health()
        
        # Test spam messages
        test_predict("WINNER! You have won $1000! Call 08002986030 NOW!")
        test_predict("FREE entry in 2 a wkly comp to win FA Cup final tkts!")
        test_predict("Congratulations! Visit http://suspicious-site.com to claim prize")
        
        # Test ham messages
        test_predict("Hey, how are you? Want to meet for coffee tomorrow?")
        test_predict("Meeting at 3pm in conference room B")
        test_predict("Can you pick up some milk on your way home?")
        
        # Test URL checking (if PhishTank API key is configured)
        test_check_url("http://example.com")
        
        print("\n" + "="*60)
        print("ALL TESTS COMPLETED")
        print("="*60)
        
    except requests.exceptions.ConnectionError:
        print("\nERROR: Could not connect to ML service")
        print("Make sure the Flask server is running:")
        print("  python3 ml-service/app.py")
    except Exception as e:
        print("\nERROR: {}".format(str(e)))


if __name__ == "__main__":
    run_tests()
