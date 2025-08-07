import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import gradio as gr

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

# Load data function
def load_data(filepath):
    data = []
    with open(filepath, 'r', encoding='utf-8') as file:
        for line in file:
            if ";" in line:
                text, label = line.strip().split(';')
                data.append((text, label))
    return pd.DataFrame(data, columns=["text", "label"])

# Load datasets
train_df = load_data(r"C:\Users\indra\Downloads\archive (4)\test.txt")
val_df = load_data(r"C:\Users\indra\Downloads\archive (4)\val.txt")
test_df = load_data(r"C:\Users\indra\Downloads\archive (4)\train.txt")

# Preprocess text
train_df["clean_text"] = train_df["text"].apply(clean_text)
val_df["clean_text"] = val_df["text"].apply(clean_text)
test_df["clean_text"] = test_df["text"].apply(clean_text)

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer(max_features=5000)
X_train = vectorizer.fit_transform(train_df["clean_text"])
X_val = vectorizer.transform(val_df["clean_text"])
y_train = train_df["label"]
y_val = val_df["label"]

# Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict function
def predict_emotion(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]
    return prediction

# Gradio GUI
interface = gr.Interface(
    fn=predict_emotion,
    inputs=gr.Textbox(lines=3, placeholder="Type a sentence here..."),
    outputs="text",
    title="Emotion Detection from Text",
    description="Enter any sentence to detect its emotion (joy, sadness, anger, etc.)"
)

interface.launch()
