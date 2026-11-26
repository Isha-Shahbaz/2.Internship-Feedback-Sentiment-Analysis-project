# Sentiment Analysis of Internship Feedback (Python Project)

## Files
- `feedback_dataset.csv`: 360 synthetic labeled comments (120 Positive, 120 Negative, 120 Neutral)
- `train_model.py`: trains TF-IDF + Logistic Regression and reports metrics
- `predict.py`: interactive sentiment prediction for a new feedback comment
- `requirements.txt`: dependencies

## How to run (Windows)
1. Extract this ZIP.
2. Install Python 3.10 or newer.
3. Open Command Prompt in this project folder.
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Train model:
   ```bash
   python train_model.py
   ```
6. Predict sentiment:
   ```bash
   python predict.py
   ```
   Enter a feedback sentence when prompted.

## Categories
- Positive: favorable, satisfied, supportive comments
- Negative: concerns, dissatisfaction, problems
- Neutral: mostly factual statements without strong polarity

## Dataset columns
- `feedback_id`: unique example identifier
- `feedback_text`: text of the review
- `sentiment`: target class (Positive, Negative, Neutral)

## Important
All 360 dataset comments are synthetic examples generated for a classroom demo. They are not real intern reviews. Since the examples use simple patterns, model scores may be unusually high and do not represent performance on real-world comments. For actual use, gather a diverse and properly labeled dataset, assess errors and fairness, protect anonymity, and use outputs only as a human-reviewed summary aid.
