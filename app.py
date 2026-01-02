# ===============================================
# 💬 Health Eye Chatbot (Bahasa Indonesia)
# ===============================================

import streamlit as st
import json
import random
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import os

# === 1️⃣ Cegah error FileExistsError ===
# Pastikan NLTK hanya download jika belum ada
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# === 2️⃣ Preprocessing Function ===
stop_words = set(stopwords.words('indonesian'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[0-9]+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# === 3️⃣ Load Data & Model ===
# Pastikan file berada di folder yang sama dengan app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
json_path = os.path.join(BASE_DIR, 'intents.json')
csv_path = os.path.join(BASE_DIR, 'cleaned_patterns.csv')
model_path = os.path.join(BASE_DIR, 'tfidf_vectorizer.pkl')

# Load file
try:
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    df = pd.read_csv(csv_path)
    vectorizer = joblib.load(model_path)
    X = vectorizer.transform(df['cleaned_pattern'])
except FileNotFoundError as e:
    st.error(f"❌ File tidak ditemukan: {e.filename}")
    st.stop()

# === 4️⃣ Fungsi Chatbot ===
def chatbot_tfidf_response(user_input):
    user_input_clean = clean_text(user_input)
    user_vec = vectorizer.transform([user_input_clean])
    similarities = cosine_similarity(user_vec, X)
    idx = similarities.argmax()
    score = similarities[0][idx]

    # Ambang batas kemiripan
    if score < 0.2:
        notfound_responses = [
            "Maaf, saya belum mengerti pertanyaan Anda.",
            "Bisa tolong dijelaskan lagi?",
            "Saya tidak menemukan jawaban yang sesuai, coba tanya hal lain ya.",
            "Pertanyaan Anda belum ada di data saya."
        ]
        return random.choice(notfound_responses)

    tag = df.iloc[idx]['tag']
    for intent in data['intents']:
        if intent['tag'] == tag:
            return random.choice(intent['responses'])

# === 5️⃣ Streamlit UI ===
st.set_page_config(page_title="Health Eye Chatbot", page_icon="👁️", layout="centered")
st.title("💬 Health Eye Chatbot (Bahasa Indonesia)")
st.caption("Tanyakan apa saja tentang **kesehatan mata** 👁️")

user_input = st.text_input("Ketik pertanyaan kamu di sini:")

if st.button("Kirim"):
    if user_input.strip():
        response = chatbot_tfidf_response(user_input)
        st.markdown(f"**🤖 Chatbot:** {response}")
    else:
        st.warning("Silakan ketik pertanyaan terlebih dahulu.")
