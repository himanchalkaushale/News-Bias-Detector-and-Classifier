from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
import joblib
import os
import numpy as np

class BiasClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words='english')
        self.classifier = LogisticRegression(class_weight='balanced', solver='lbfgs', max_iter=1000, random_state=42)
        self.pipeline = Pipeline([
            ('tfidf', self.vectorizer),
            ('clf', self.classifier)
        ])
        self.fitted = False
        self.classes_ = []

    def train(self, texts, labels):
        """
        Trains the bias classifier.
        Args:
            texts (list): List of article texts.
            labels (list): List of bias labels (e.g., 'Left', 'Center', 'Right').
        """
        self.pipeline.fit(texts, labels)
        self.fitted = True
        self.classes_ = self.pipeline.classes_

    def predict(self, text):
        """
        Predicts the political bias of a single text.
        Returns:
            dict: {'label': str, 'confidence': float, 'probs': dict}
        """
        if not self.fitted:
            return {'label': 'Model not trained', 'confidence': 0.0, 'probs': {}}
            
        # Predict probability
        probs = self.pipeline.predict_proba([text])[0]
        prediction_idx = np.argmax(probs)
        label = self.classes_[prediction_idx]
        confidence = probs[prediction_idx]
        
        prob_dict = {self.classes_[i]: float(p) for i, p in enumerate(probs)}
        
        return {
            'label': label,
            'confidence': confidence,
            'probs': prob_dict
        }

    def save(self, path):
        if not os.path.exists(path):
            os.makedirs(path)
        joblib.dump(self.pipeline, os.path.join(path, 'bias_model.pkl'))

    def load(self, path):
        model_path = os.path.join(path, 'bias_model.pkl')
        if os.path.exists(model_path):
            self.pipeline = joblib.load(model_path)
            self.vectorizer = self.pipeline.named_steps['tfidf']
            self.classifier = self.pipeline.named_steps['clf']
            self.classes_ = self.pipeline.classes_
            self.fitted = True
            return True
        return False

