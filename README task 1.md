# Support Ticket Classification System

## Project Overview

This project implements an automated customer support ticket classification system that performs multi-task classification and information extraction. The system analyzes customer support tickets to classify issue types, determine urgency levels, and extract relevant entities such as products, dates, and complaint keywords.

## Dataset

The project uses a dataset of 1000 customer support tickets stored in `ai_dev_assignment_tickets_complex_1000.xls` containing:

- **Ticket Text**: Customer complaint or inquiry descriptions
- **Issue Type**: Categories include Technical, Billing, Delivery, Service Request, Product Inquiry, and Installation
- **Urgency Level**: Low, Medium, or High priority
- **Product**: 10 different products (SmartWatch V2, UltraClean Vacuum, SoundWave 300, PhotoSnap Cam, Vision LED TV, EcoBreeze AC, RoboChef Blender, FitRun Treadmill, PowerMax Battery, ProTab X1)

After cleaning, the dataset contains 973 valid samples with complete information.

## Technologies and Libraries

### Core Libraries
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computations
- **matplotlib**: Data visualization
- **seaborn**: Statistical data visualization

### Natural Language Processing
- **nltk**: Text preprocessing, tokenization, lemmatization, stopword removal
- **scikit-learn**: Machine learning models and feature extraction
- **vaderSentiment**: Sentiment analysis

### Machine Learning Models
- **Logistic Regression**: Baseline linear classification
- **Random Forest**: Ensemble tree-based classifier
- **Linear SVM**: Support Vector Machine with linear kernel
- **TF-IDF Vectorizer**: Text feature extraction

### Web Interface
- **gradio**: Interactive web interface for predictions

### Utilities
- **dateutil**: Date parsing and extraction
- **re**: Regular expressions for pattern matching
- **scipy**: Sparse matrix operations

## Installation Requirements

Install all required packages using pip:

```bash
pip install pandas numpy matplotlib seaborn nltk scikit-learn vaderSentiment gradio python-dateutil scipy xlrd openpyxl
```

### NLTK Data Downloads

The notebook automatically downloads required NLTK data:
- punkt (tokenization)
- stopwords (stopword removal)
- wordnet (lemmatization)
- averaged_perceptron_tagger (POS tagging)
- punkt_tab (tokenization tables)

## How to Run

1. Ensure the dataset file `ai_dev_assignment_tickets_complex_1000.xls` is in the same directory as the notebook
2. Open `main.ipynb` in Jupyter Notebook, JupyterLab, or VS Code
3. Run all cells sequentially from top to bottom
4. The Gradio web interface will launch at `http://localhost:7860`

## Project Pipeline

### 1. Exploratory Data Analysis and Data Cleaning

- Load dataset using pandas
- Analyze data structure, missing values, and distributions
- Remove records with missing ticket text, issue type, or urgency level
- Filter out empty text entries
- Final dataset: 973 valid samples

### 2. Text Preprocessing

Text preprocessing pipeline includes:
- Convert to lowercase
- Remove special characters and punctuation
- Remove extra whitespace
- Tokenization using NLTK word_tokenize
- Remove stopwords (excluding negation words: not, no, never, nor, neither)
- Lemmatization using WordNetLemmatizer
- Preserve important context words

### 3. Feature Engineering

**Sentiment Features**:
- Compound sentiment score (VADER)
- Positive sentiment score
- Negative sentiment score

**Custom Text Features**:
- Urgency word count (urgent, asap, immediately, emergency, critical, quickly, hurry)
- Complaint word count (broken, error, fail, issue, problem, wrong, defect, late, delay, damage)
- Character count
- Word count
- Average word length
- Exclamation mark count
- Question mark count
- Uppercase character ratio

**TF-IDF Features**:
- Max features: 1000
- N-gram range: (1, 2) - unigrams and bigrams
- Minimum document frequency: 2
- Sublinear term frequency scaling

**Feature Scaling**:
- StandardScaler applied to custom numerical features
- Combined with TF-IDF sparse matrix using hstack

### 4. Model Training - Issue Type Classification

Three models trained and evaluated:

| Model | Accuracy | F1-Weighted | F1-Macro |
|-------|----------|-------------|----------|
| Random Forest | 100% | 1.00 | 1.00 |
| Logistic Regression | 100% | 1.00 | 1.00 |
| Linear SVM | 100% | 1.00 | 1.00 |

**Best Model**: Random Forest (selected as best issue type classifier)

**Configuration**:
- n_estimators: 100
- max_depth: 20
- random_state: 42
- n_jobs: -1 (parallel processing)

### 5. Model Training - Urgency Level Classification

Three models trained and evaluated:

| Model | Accuracy | F1-Weighted | F1-Macro |
|-------|----------|-------------|----------|
| Linear SVM (Enhanced) | 43% | 0.43 | 0.42 |
| Logistic Regression | 41% | 0.41 | 0.40 |
| Random Forest | 41% | 0.41 | 0.39 |
| Linear SVM (Base) | 40% | 0.40 | 0.39 |

**Best Model**: Linear SVM with Enhanced Features

**Enhancement Strategy**:
- First predict issue type using Random Forest
- Encode predicted issue type as one-hot features
- Combine with original features for urgency prediction
- Apply GridSearchCV for hyperparameter tuning (C parameter)
- Best C value: 1.0

### 6. Entity Extraction

Rule-based extraction system for:

**Product Detection**:
- Pattern matching against 10 known products
- Case-insensitive string matching

**Date Extraction**:
- Multiple date format patterns (DD/MM/YYYY, DD-MM-YYYY, DD Month YYYY)
- Fuzzy date parsing using dateutil
- Standardized output format: YYYY-MM-DD

**Complaint Keyword Extraction**:
- Technical keywords: broken, error, bug, crash, freeze, slow, not working
- Service keywords: late, delay, delayed, waiting, unresponsive
- Quality keywords: defective, defect, poor, damaged, damage, wrong

**Entity Extraction Accuracy**: 91% on test set

### 7. Complete Prediction Pipeline

The `predict_ticket()` function performs end-to-end prediction:

1. Preprocess input text
2. Extract TF-IDF features
3. Calculate custom features
4. Predict issue type with confidence scores
5. Enhance features with predicted issue type
6. Predict urgency level with confidence scores
7. Extract entities (products, dates, keywords)
8. Return comprehensive results

### 8. Gradio Web Interface

Interactive web application features:
- Text input for ticket description
- Example tickets for quick testing
- Real-time predictions
- Confidence scores visualization
- Issue type classification with probability distribution
- Urgency level assessment with scores
- Extracted entity information
- Quick summary with routing recommendations

**Interface Sections**:
- Input panel with example tickets
- Quick summary of analysis
- Detailed issue classification breakdown
- Urgency assessment with visual bars
- Extracted information display

### 9. Visualizations

Generated visualizations include:

**Data Distribution Charts**:
- Issue type distribution (bar chart)
- Urgency level distribution (color-coded bar chart)
- Text length distribution by urgency (histogram)
- Product distribution (horizontal bar chart)

**Model Performance Charts**:
- Confusion matrix for issue type classification
- Confusion matrix for urgency level classification
- Feature importance analysis (top 20 features)
- Model performance comparison (accuracy, F1-weighted, F1-macro)

All visualizations saved as high-resolution PNG files (300 DPI).

### 10. Model Evaluation and Validation

**Issue Type Model**:
- Perfect 100% accuracy on test set
- Zero classification errors
- Excellent generalization

**Urgency Level Model**:
- 43% accuracy on test set
- Challenging multi-class problem
- Common confusion between Medium and High urgency
- Enhanced with issue type features for improved performance

**Entity Extraction**:
- 91% accuracy for product identification
- Robust date parsing
- Comprehensive keyword coverage

## Model Performance Summary

### Issue Classification
- Task: 6-class classification (Technical, Billing, Delivery, Service Request, Product Inquiry, Installation)
- Best Model: Random Forest
- Performance: 100% accuracy
- Training Time: Fast (ensemble of 100 trees)

### Urgency Classification
- Task: 3-class classification (Low, Medium, High)
- Best Model: Linear SVM with Enhanced Features
- Performance: 43% accuracy, 0.43 F1-weighted
- Improvement Strategy: Feature augmentation with predicted issue types

### Entity Extraction
- Task: Information extraction
- Method: Rule-based pattern matching
- Product Accuracy: 91%
- Date Extraction: Multiple format support
- Keyword Coverage: Comprehensive complaint vocabulary

## Key Features

1. **Multi-Task Classification**: Simultaneous issue type and urgency prediction
2. **Feature Engineering**: 11 custom features plus TF-IDF vectorization
3. **Sentiment Analysis**: VADER sentiment scores for emotional context
4. **Entity Recognition**: Automatic extraction of products, dates, and keywords
5. **Enhanced Features**: Issue type predictions used to improve urgency classification
6. **Interactive Interface**: Gradio web UI for real-time predictions
7. **Comprehensive Evaluation**: Confusion matrices, feature importance, error analysis
8. **Production-Ready Pipeline**: Complete end-to-end prediction function

## File Structure

```
TASK 1/
├── main.ipynb                                      # Main Jupyter notebook
├── ai_dev_assignment_tickets_complex_1000.xls     # Dataset file
├── README.md                                       # This file
├── data_distributions.png                         # Generated visualization
├── confusion_matrix_issue_type.png                # Issue type confusion matrix
├── confusion_matrix_urgency.png                   # Urgency confusion matrix
├── feature_importance.png                         # Feature importance chart
└── model_performance.png                          # Model comparison chart
```

## Usage Examples

### Example 1: Technical Issue (High Urgency)
```
Input: "My Vision LED TV has a broken screen. It stopped working after 5 days. This is urgent!"

Output:
- Issue Type: Technical (100% confidence)
- Urgency: High
- Products: Vision LED TV
- Keywords: broken
```

### Example 2: Billing Inquiry (Low Urgency)
```
Input: "I have a billing question about my ProTab X1. Can you help?"

Output:
- Issue Type: Billing
- Urgency: Low/Medium
- Products: ProTab X1
- Keywords: None
```

### Example 3: Delivery Complaint (Medium Urgency)
```
Input: "Order #12345 for UltraClean Vacuum is 10 days late. I contacted support on 15 March but no response."

Output:
- Issue Type: Delivery
- Urgency: Medium/High
- Products: UltraClean Vacuum
- Dates: 2026-03-15
- Keywords: late
```

## Model Interpretability

### Most Important Features for Issue Classification

The Random Forest model relies heavily on:
- Product-specific keywords in TF-IDF features
- Action words (install, charge, deliver, return)
- Technical terminology (error, broken, defect)
- Service-related terms (support, help, question)
- Custom features: complaint_word_count, urgency_word_count

### Urgency Level Indicators

High urgency signals:
- Urgency words: urgent, asap, immediately, emergency, critical
- Negative sentiment scores
- High exclamation mark count
- Words indicating severity: broken, failed, not working
- Short response time expectations

## Limitations and Future Improvements

### Current Limitations
1. Urgency classification accuracy is moderate (43%)
2. Limited to 10 predefined products
3. Rule-based entity extraction may miss variations
4. No handling of multi-product tickets
5. English language only

### Potential Improvements
1. Collect more labeled urgency data for better model training
2. Implement deep learning models (BERT, RoBERTa) for improved accuracy
3. Add named entity recognition (NER) for better entity extraction
4. Multi-language support with translation
5. Real-time learning from user feedback
6. Integration with actual ticketing systems
7. Add priority scoring beyond Low/Medium/High
8. Implement clustering for discovering new issue categories
9. Add explainability features (LIME, SHAP) for predictions
10. Deploy as REST API for production use

## Technical Notes

### Data Preprocessing Considerations
- Stopwords are removed but negation words are preserved
- Lemmatization chosen over stemming for better interpretability
- TF-IDF features limited to 1000 to avoid overfitting
- Stratified train-test split ensures balanced class distribution

### Model Selection Rationale
- Random Forest selected for issue type due to perfect accuracy and feature importance
- Linear SVM selected for urgency due to better handling of high-dimensional sparse features
- Class weighting applied to handle class imbalance
- GridSearchCV used for hyperparameter optimization

### Performance Considerations
- Sparse matrix operations for memory efficiency
- Parallel processing (n_jobs=-1) for faster training
- Sublinear TF scaling to dampen feature weights
- StandardScaler for custom features to ensure comparable scales

## Running Instructions

Simply run all cells in the notebook sequentially:

1. Cell 1: Import libraries
2. Cells 2-23: Data loading, EDA, and cleaning
3. Cells 24-39: Text preprocessing
4. Cells 40-56: Feature engineering
5. Cells 57-66: TF-IDF vectorization and train-test split
6. Cells 67-88: Issue type model training
7. Cells 89-112: Urgency level model training
8. Cells 113-123: Entity extraction
9. Cells 124-129: Complete prediction pipeline and Gradio interface
10. Cells 130-140: Visualizations
11. Cells 141-158: Model evaluation and validation

The Gradio interface will launch automatically when you reach cell 129. You can interact with it in your browser while continuing to run the remaining cells.

## Author Notes

This project demonstrates a complete machine learning pipeline for text classification, from data exploration through model deployment. The system achieves perfect accuracy on issue type classification and provides a robust framework for automated ticket routing in customer support systems.

The combination of traditional machine learning techniques (TF-IDF, SVM, Random Forest) with modern NLP practices (sentiment analysis, feature engineering) creates an effective and interpretable solution suitable for production deployment.
