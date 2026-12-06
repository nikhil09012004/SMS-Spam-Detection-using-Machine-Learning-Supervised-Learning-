"""
SMS Spam Detection Model Training Script
Implements proper train-test split, handles class imbalance, and evaluates multiple models
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB, BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             confusion_matrix, classification_report, roc_auc_score)
from sklearn.pipeline import Pipeline
from preprocessing import TextPreprocessor
import warnings
warnings.filterwarnings('ignore')


class SpamDetectionTrainer:
    """
    Comprehensive training pipeline for SMS spam detection
    """
    
    def __init__(self, data_path='spam.csv'):
        """
        Initialize trainer with dataset
        
        Args:
            data_path (str): Path to spam.csv file
        """
        self.data_path = data_path
        self.preprocessor = TextPreprocessor()
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_pipeline = None
        
    def load_and_clean_data(self):
        """
        Load and perform initial data cleaning
        """
        print("Loading dataset...")
        # Load with proper encoding
        df = pd.read_csv(self.data_path, encoding='latin-1')
        
        # Drop unnecessary columns
        df = df[['v1', 'v2']]
        
        # Rename columns
        df.columns = ['label', 'message']
        
        # Remove duplicates
        original_size = len(df)
        df = df.drop_duplicates(subset=['message'], keep='first')
        print(f"Removed {original_size - len(df)} duplicate messages")
        
        # Encode labels: ham=0, spam=1
        df['target'] = df['label'].map({'ham': 0, 'spam': 1})
        
        print(f"Dataset size: {len(df)} messages")
        print(f"Spam: {sum(df['target'] == 1)} ({sum(df['target'] == 1)/len(df)*100:.2f}%)")
        print(f"Ham: {sum(df['target'] == 0)} ({sum(df['target'] == 0)/len(df)*100:.2f}%)")
        
        self.df = df
        return df
    
    def preprocess_data(self):
        """
        Apply text preprocessing to all messages
        """
        print("\nPreprocessing messages...")
        self.df['processed_message'] = self.df['message'].apply(self.preprocessor.transform)
        
        # Remove any empty processed messages
        self.df = self.df[self.df['processed_message'].str.len() > 0]
        print(f"Preprocessed {len(self.df)} messages")
        
    def split_data(self, test_size=0.2, random_state=42):
        """
        Perform stratified train-test split
        
        Args:
            test_size (float): Proportion of test set
            random_state (int): Random seed for reproducibility
        """
        print(f"\nSplitting data (train: {int((1-test_size)*100)}%, test: {int(test_size*100)}%)...")
        
        X = self.df['processed_message']
        y = self.df['target']
        
        # Stratified split to maintain class distribution
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set: {len(self.X_train)} messages")
        print(f"Test set: {len(self.X_test)} messages")
        print(f"Train spam ratio: {sum(self.y_train)/len(self.y_train)*100:.2f}%")
        print(f"Test spam ratio: {sum(self.y_test)/len(self.y_test)*100:.2f}%")
        
    def vectorize_text(self, max_features=3000):
        """
        Apply TF-IDF vectorization
        CRITICAL: Fit only on training data to prevent data leakage
        
        Args:
            max_features (int): Maximum number of features
        """
        print(f"\nApplying TF-IDF vectorization (max_features={max_features})...")
        
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),  # Unigrams and bigrams
            min_df=2,  # Ignore terms that appear in less than 2 documents
            max_df=0.95  # Ignore terms that appear in more than 95% of documents
        )
        
        # Fit ONLY on training data
        self.X_train_vec = self.vectorizer.fit_transform(self.X_train)
        
        # Transform test data using the fitted vectorizer
        self.X_test_vec = self.vectorizer.transform(self.X_test)
        
        print(f"Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        print(f"Training matrix shape: {self.X_train_vec.shape}")
        print(f"Test matrix shape: {self.X_test_vec.shape}")
        
    def train_models(self):
        """
        Train multiple classification models
        Using class_weight='balanced' to handle class imbalance
        """
        print("\n" + "="*60)
        print("TRAINING MODELS")
        print("="*60)
        
        # Define models with balanced class weights where applicable
        self.models = {
            'Multinomial Naive Bayes': MultinomialNB(alpha=0.1),
            'Bernoulli Naive Bayes': BernoulliNB(alpha=0.1),
            'Logistic Regression': LogisticRegression(
                max_iter=1000, 
                class_weight='balanced',
                random_state=42
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=10,
                class_weight='balanced',
                random_state=42
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            ),
            'SVC': SVC(
                kernel='rbf',
                probability=True,
                class_weight='balanced',
                random_state=42
            ),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
            'AdaBoost': AdaBoostClassifier(
                n_estimators=50,
                random_state=42
            ),
            'Extra Trees': ExtraTreesClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
        }
        
        # Train and evaluate each model
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            model.fit(self.X_train_vec, self.y_train)
            
            # Predictions
            y_pred = model.predict(self.X_test_vec)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, zero_division=0)
            recall = recall_score(self.y_test, y_pred, zero_division=0)
            f1 = f1_score(self.y_test, y_pred, zero_division=0)
            
            # Store results
            self.results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'predictions': y_pred
            }
            
            print(f"Accuracy:  {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall:    {recall:.4f}")
            print(f"F1-Score:  {f1:.4f}")
    
    def evaluate_models(self):
        """
        Comprehensive evaluation and comparison of all models
        """
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        # Create comparison dataframe
        comparison_data = []
        for name, metrics in self.results.items():
            comparison_data.append({
                'Model': name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('F1-Score', ascending=False)
        
        print("\n" + comparison_df.to_string(index=False))
        
        # Select best model based on F1-score
        best_model_name = comparison_df.iloc[0]['Model']
        self.best_model = self.results[best_model_name]['model']
        
        print(f"\n{'='*60}")
        print(f"BEST MODEL: {best_model_name}")
        print(f"{'='*60}")
        
        # Detailed evaluation of best model
        y_pred = self.results[best_model_name]['predictions']
        
        print("\nClassification Report:")
        print(classification_report(
            self.y_test, 
            y_pred, 
            target_names=['Ham', 'Spam'],
            zero_division=0
        ))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(self.y_test, y_pred)
        print(f"                Predicted")
        print(f"              Ham    Spam")
        print(f"Actual Ham   {cm[0][0]:4d}   {cm[0][1]:4d}")
        print(f"       Spam  {cm[1][0]:4d}   {cm[1][1]:4d}")
        
        # Calculate additional metrics
        tn, fp, fn, tp = cm.ravel()
        print(f"\nDetailed Metrics:")
        print(f"True Negatives (Ham correctly identified):  {tn}")
        print(f"False Positives (Ham incorrectly as Spam):  {fp}")
        print(f"False Negatives (Spam incorrectly as Ham):  {fn}")
        print(f"True Positives (Spam correctly identified): {tp}")
        
        return best_model_name
    
    def create_pipeline(self, model_name):
        """
        Create a complete pipeline with preprocessing and best model
        
        Args:
            model_name (str): Name of the best model
        """
        print(f"\nCreating production pipeline...")
        
        # Create pipeline with vectorizer and model
        self.best_pipeline = Pipeline([
            ('vectorizer', self.vectorizer),
            ('classifier', self.best_model)
        ])
        
        print(f"Pipeline created: Vectorizer + {model_name}")
        
    def save_artifacts(self, output_dir='models'):
        """
        Save trained model, vectorizer, and preprocessor
        
        Args:
            output_dir (str): Directory to save artifacts
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nSaving model artifacts to '{output_dir}/'...")
        
        # Save complete pipeline
        pipeline_path = os.path.join(output_dir, 'spam_classifier_pipeline.pkl')
        with open(pipeline_path, 'wb') as f:
            pickle.dump(self.best_pipeline, f)
        print(f"✓ Saved pipeline: {pipeline_path}")
        
        # Save preprocessor
        preprocessor_path = os.path.join(output_dir, 'text_preprocessor.pkl')
        with open(preprocessor_path, 'wb') as f:
            pickle.dump(self.preprocessor, f)
        print(f"✓ Saved preprocessor: {preprocessor_path}")
        
        # Save vectorizer separately (backup)
        vectorizer_path = os.path.join(output_dir, 'tfidf_vectorizer.pkl')
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        print(f"✓ Saved vectorizer: {vectorizer_path}")
        
        # Save best model separately (backup)
        model_path = os.path.join(output_dir, 'best_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(self.best_model, f)
        print(f"✓ Saved model: {model_path}")
        
        print("\nAll artifacts saved successfully!")
        
    def test_pipeline(self):
        """
        Test the saved pipeline with sample messages
        """
        print("\n" + "="*60)
        print("TESTING PRODUCTION PIPELINE")
        print("="*60)
        
        test_messages = [
            "WINNER!! You have won a $1000 prize! Call now!",
            "Hey, are you free for lunch tomorrow?",
            "Congratulations! You've been selected for a FREE vacation. Click here!",
            "Can you pick up some milk on your way home?",
            "URGENT: Your account will be closed. Verify now at suspicious-link.com",
            "Meeting at 3pm in conference room B"
        ]
        
        for i, msg in enumerate(test_messages, 1):
            # Preprocess
            processed = self.preprocessor.transform(msg)
            
            # Predict
            prediction = self.best_pipeline.predict([processed])[0]
            proba = self.best_pipeline.predict_proba([processed])[0]
            
            label = "SPAM" if prediction == 1 else "HAM"
            confidence = proba[prediction] * 100
            
            print(f"\nTest {i}:")
            print(f"Message: {msg}")
            print(f"Prediction: {label} (confidence: {confidence:.2f}%)")


def main():
    """
    Main training execution
    """
    print("="*60)
    print("SMS SPAM DETECTION - MODEL TRAINING")
    print("="*60)
    
    # Initialize trainer
    trainer = SpamDetectionTrainer(data_path='spam.csv')
    
    # Execute training pipeline
    trainer.load_and_clean_data()
    trainer.preprocess_data()
    trainer.split_data(test_size=0.2, random_state=42)
    trainer.vectorize_text(max_features=3000)
    trainer.train_models()
    best_model_name = trainer.evaluate_models()
    trainer.create_pipeline(best_model_name)
    trainer.save_artifacts(output_dir='models')
    trainer.test_pipeline()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("1. Review model performance metrics")
    print("2. Test the saved pipeline with your own messages")
    print("3. Integrate into Flask ML service")


if __name__ == "__main__":
    main()
