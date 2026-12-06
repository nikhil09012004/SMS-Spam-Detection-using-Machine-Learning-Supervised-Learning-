# -*- coding: utf-8 -*-
"""
Test script for preprocessing module
Verifies that text preprocessing is working correctly
"""

from preprocessing import TextPreprocessor

def test_preprocessing():
    """
    Test the text preprocessing pipeline
    """
    preprocessor = TextPreprocessor()
    
    print("="*60)
    print("TESTING TEXT PREPROCESSING")
    print("="*60)
    
    test_cases = [
        {
            'name': 'Spam with URL and special chars',
            'input': 'WINNER!! You have won $1000! Visit http://fake-site.com NOW!!!',
            'expected_keywords': ['winner', 'won']
        },
        {
            'name': 'Ham message',
            'input': 'Hey, how are you? Want to meet for coffee tomorrow?',
            'expected_keywords': ['hey', 'coffe', 'tomorrow']
        },
        {
            'name': 'Spam with phone number',
            'input': 'FREE entry! Call 08002986030 to claim your prize',
            'expected_keywords': ['free', 'entri', 'claim', 'prize']
        },
        {
            'name': 'Ham with email',
            'input': 'Can you send that report to john@company.com?',
            'expected_keywords': ['send', 'report']
        },
        {
            'name': 'Short message',
            'input': 'Ok',
            'expected_keywords': []
        }
    ]
    
    all_passed = True
    
    for i, test in enumerate(test_cases, 1):
        print("\nTest {}: {}".format(i, test['name']))
        print("Input:  {}".format(test['input']))
        
        # Preprocess
        result = preprocessor.transform(test['input'])
        print("Output: {}".format(result))
        
        # Extract features
        features = preprocessor.extract_features(test['input'])
        print("Features: {}".format(features))
        
        # Validate
        if result or len(test['expected_keywords']) == 0:
            print("PASSED")
        else:
            print("FAILED: Empty result")
            all_passed = False
    
    print("\n" + "="*60)
    if all_passed:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
    print("="*60)

if __name__ == "__main__":
    test_preprocessing()
