# -*- coding: utf-8 -*-
"""
Text Preprocessing Module for SMS Spam Detection
Handles all text cleaning and transformation operations
"""

import re
import string
import nltk
import os
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Prefer resources bundled during the deployment build.
nltk.data.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nltk_data'))

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


class TextPreprocessor:
    """
    Comprehensive text preprocessing for SMS messages
    """
    
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
    def transform(self, text):
        """
        Apply complete preprocessing pipeline to text
        
        Args:
            text (str): Raw SMS message
            
        Returns:
            str: Cleaned and preprocessed text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove phone numbers (various formats)
        text = re.sub(r'\d{5,}', '', text)  # Remove long number sequences
        
        # Tokenization
        tokens = nltk.word_tokenize(text)
        
        # Remove punctuation and special characters
        tokens = [token for token in tokens if token.isalnum()]
        
        # Remove stopwords and short words
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
        
        # Apply stemming
        tokens = [self.stemmer.stem(token) for token in tokens]
        
        # Join tokens back to string
        processed_text = ' '.join(tokens)
        
        return processed_text
    
    def extract_features(self, text):
        """
        Extract additional features from text
        
        Args:
            text (str): Raw SMS message
            
        Returns:
            dict: Dictionary of extracted features
        """
        features = {
            'num_characters': len(text),
            'num_words': len(text.split()),
            'num_sentences': len(re.split(r'[.!?]+', text)),
            'num_uppercase': sum(1 for c in text if c.isupper()),
            'num_special_chars': sum(1 for c in text if c in string.punctuation),
            'has_url': 1 if re.search(r'http\S+|www\S+', text) else 0,
            'has_email': 1 if re.search(r'\S+@\S+', text) else 0,
            'has_phone': 1 if re.search(r'\d{5,}', text) else 0,
            'percent_uppercase': sum(1 for c in text if c.isupper()) / len(text) * 100 if len(text) > 0 else 0
        }
        return features


# Helper function for backward compatibility
def transform_text(text):
    """
    Standalone preprocessing function
    
    Args:
        text (str): Raw SMS message
        
    Returns:
        str: Preprocessed text
    """
    preprocessor = TextPreprocessor()
    return preprocessor.transform(text)


if __name__ == "__main__":
    # Test the preprocessor
    test_messages = [
        "WINNER!! You have won a $1000 prize! Call 08002986030 NOW!",
        "Hey, how are you? Want to meet for coffee tomorrow?",
        "FREE entry to win 5000! Text WIN to 87121",
        "Don't forget about the meeting at 3pm today"
    ]
    
    preprocessor = TextPreprocessor()
    
    print("Text Preprocessing Test\n" + "="*50)
    for i, msg in enumerate(test_messages, 1):
        print("\nMessage {}:".format(i))
        print("Original: {}".format(msg))
        print("Processed: {}".format(preprocessor.transform(msg)))
        features = preprocessor.extract_features(msg)
        print("Features: {}".format(features))
