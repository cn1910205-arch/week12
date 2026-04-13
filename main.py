import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("data/dataset.csv")

# Vectorize text
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# Train model
model = LogisticRegression()
model.fit(X, y)

# Test sentences
test_sentences = [
    "I love this",
    "This is bad",
    "awesome movie",
    "worst film ever"
]

X_test = vectorizer.transform(test_sentences)
predictions = model.predict(X_test)

# Print results
for sent, pred in zip(test_sentences, predictions):
    print(f"{sent} --> {pred}")