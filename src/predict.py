import pickle
from preprocess import clean_text

# Load model and vectorizer
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Take user input
text = input("Enter a review: ")

# Clean text
cleaned = clean_text(text)

# Convert to vector
vector = vectorizer.transform([cleaned])

# Predict
prediction = model.predict(vector)[0]

# Output result
if prediction == 1:
    print("Sentiment: Positive 😊")
else:
    print("Sentiment: Negative 😠")