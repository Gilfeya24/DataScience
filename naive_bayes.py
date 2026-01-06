
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report

# Sample dataset (documents + labels)
documents = [
    "I love this movie, it was fantastic and enjoyable",
    "What a great film, I will watch it again",
    "Absolutely wonderful acting and story",
    "This movie was terrible and boring",
    "I hated the film, it was the worst",
    "Awful experience, not recommended",
    "The product is amazing and works well",
    "Excellent quality, I really like it",
    "Very disappointing, it broke immediately",
    "Poor quality, not worth the money"
]

# Labels (1 = positive, 0 = negative)
labels = [1, 1, 1, 0, 0, 0, 1, 1, 0, 0]

# Convert text to numerical vectors (Bag of Words)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(documents)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.3, random_state=42)

# Naive Bayes Classifier
nb = MultinomialNB()
nb.fit(X_train, y_train)

# Predictions
y_pred = nb.predict(X_test)

# Evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='binary')
recall = recall_score(y_test, y_pred, average='binary')

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("\nDetailed Report:\n", classification_report(y_test, y_pred))
