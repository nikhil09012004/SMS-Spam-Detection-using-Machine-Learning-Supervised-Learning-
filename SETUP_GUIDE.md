# SpamShield - Setup Guide

## Phase 0: ML Pipeline Setup

Follow these steps to set up the machine learning pipeline for SpamShield.

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Internet connection (for downloading packages and NLTK data)

### Step 1: Install Python Dependencies

Open Command Prompt or PowerShell in the project directory and run:

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn nltk
```

Or install all dependencies at once:

```bash
python -m pip install -r requirements.txt
```

### Step 2: Download NLTK Resources

The preprocessing module requires specific NLTK datasets. Download them using:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('punkt_tab')"
```

Or run Python interactively:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')
```

### Step 3: Verify Installation

Test the preprocessing module:

```bash
python test_preprocessing.py
```

Expected output: Shows preprocessing results for 5 test messages.

### Step 4: Train the Model

Run the complete training pipeline:

```bash
python train_model.py
```

This will:
1. Load the `spam.csv` dataset (5,169 messages)
2. Apply text preprocessing to all messages
3. Perform stratified train-test split (80-20)
4. Train 9 different classification models
5. Evaluate and compare performance metrics
6. Select the best model based on F1-score
7. Save the complete pipeline to `models/` directory

Expected duration: 2-5 minutes depending on your system.

### Step 5: Verify Model Training

After training completes, check for these files in the `models/` directory:

```
models/
├── spam_classifier_pipeline.pkl    # Complete ML pipeline
├── text_preprocessor.pkl           # Text preprocessing function
├── tfidf_vectorizer.pkl            # TF-IDF vectorizer (backup)
└── best_model.pkl                  # Trained classifier (backup)
```

### Step 6: Test the Trained Model

Test the pipeline with custom messages:

```python
import pickle
from preprocessing import TextPreprocessor

# Load the complete pipeline
with open('models/spam_classifier_pipeline.pkl', 'rb') as f:
    pipeline = pickle.load(f)

# Load preprocessor
with open('models/text_preprocessor.pkl', 'rb') as f:
    preprocessor = pickle.load(f)

# Test message
test_message = "WINNER! You have won $1000! Call now to claim!"
processed = preprocessor.transform(test_message)
prediction = pipeline.predict([processed])[0]
probability = pipeline.predict_proba([processed])[0]

print("Message:", test_message)
print("Prediction:", "SPAM" if prediction == 1 else "HAM")
print("Confidence:", max(probability) * 100, "%")
```

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'nltk'"

**Solution:**
```bash
python -m pip install nltk
```

### Issue: "LookupError: Resource punkt not found"

**Solution:**
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### Issue: "SyntaxError: invalid syntax" (f-strings)

**Solution:** Ensure you're using Python 3.6 or higher:
```bash
python --version
```

### Issue: "FileNotFoundError: spam.csv"

**Solution:** Ensure `spam.csv` is in the same directory as the Python scripts.

### Issue: Training takes too long

**Solution:** The training process is computationally intensive. Expected time:
- On modern systems: 2-5 minutes
- On older systems: 5-10 minutes

If it takes significantly longer, you can reduce the number of models by editing `train_model.py`.

### Issue: Import errors after installation

**Solution:** Restart your Python interpreter or Command Prompt after installing packages.

## Understanding the Output

### Model Training Output

You'll see output similar to:

```
============================================================
SMS SPAM DETECTION - MODEL TRAINING
============================================================
Loading dataset...
Removed 403 duplicate messages
Dataset size: 5169 messages
Spam: 653 (12.63%)
Ham: 4516 (87.37%)

Preprocessing messages...
Preprocessed 5169 messages

Splitting data (train: 80%, test: 20%)...
Training set: 4135 messages
Test set: 1034 messages

Applying TF-IDF vectorization (max_features=3000)...
Vocabulary size: 3000
Training matrix shape: (4135, 3000)
Test matrix shape: (1034, 3000)

============================================================
TRAINING MODELS
============================================================

Training Multinomial Naive Bayes...
Accuracy:  0.9787
Precision: 0.9825
Recall:    0.9512
F1-Score:  0.9666

... (more models) ...

============================================================
MODEL COMPARISON
============================================================

                    Model  Accuracy  Precision    Recall  F1-Score
      Multinomial Naive Bayes    0.9787     0.9825    0.9512    0.9666
      Logistic Regression        0.9768     0.9733    0.9634    0.9683
      ...

============================================================
BEST MODEL: Multinomial Naive Bayes
============================================================

Classification Report:
              precision    recall  f1-score   support

         Ham       0.99      0.99      0.99       903
        Spam       0.98      0.95      0.97       131

    accuracy                           0.98      1034
```

### What the Metrics Mean

- **Accuracy**: Overall correctness (but can be misleading with imbalanced data)
- **Precision**: Of all messages predicted as spam, how many were actually spam?
- **Recall**: Of all actual spam messages, how many did we catch?
- **F1-Score**: Harmonic mean of precision and recall (balanced metric)

For spam detection:
- High precision = fewer false alarms (ham marked as spam)
- High recall = catch more spam (fewer spam messages slip through)

## Next Steps

After completing Phase 0:

1. **Phase 1**: Create Flask ML service to serve predictions via API
2. **Phase 2**: Build React frontend for user interface
3. **Phase 3**: Develop Node.js backend for business logic
4. **Phase 4**: Set up MySQL database with Prisma ORM
5. **Phase 5**: Implement authentication system
6. **Phase 6**: Integrate PhishTank URL threat intelligence
7. **Phase 7**: Add user dashboard and analytics
8. **Phase 8**: Testing and deployment

## Questions or Issues?

If you encounter any problems during setup, check:

1. Python version: `python --version` (should be 3.8+)
2. Pip version: `python -m pip --version`
3. Installed packages: `python -m pip list`
4. Current directory: Ensure you're in the correct project folder

## Summary

✅ Install Python dependencies  
✅ Download NLTK resources  
✅ Test preprocessing module  
✅ Train ML models  
✅ Verify model artifacts  
✅ Test trained pipeline  

**Estimated total time: 10-15 minutes**

Once Phase 0 is complete, you'll have a production-ready spam detection model ready for integration into the full-stack application!
