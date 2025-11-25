# multiagent-pitstop-ai
Explainable Multi-Agent Reinforcement Learning for Coordinated Pit-Stop and Safety-Car Strategy — using PyTorch for racing strategy AI research.
# Toxic Comment Detection using LSTM

import pandas as pd
import numpy as np
import re
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 1. Load dataset
df = pd.read_csv('train.csv')
print(df.head())

# Create binary target: toxic (1 if any label is 1)
df['toxic_flag'] = df[['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']].max(axis=1)

# 2. Preprocess text
def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^A-Za-z\s]", "", text)
    text = text.lower()
    return text

df['clean_comment'] = df['comment_text'].apply(clean_text)

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(df['clean_comment'], df['toxic_flag'], 
                                                    test_size=0.2, random_state=42)

# Tokenization
max_words = 20000
max_len = 100

tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(X_train)
X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=max_len)
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=max_len)

# 4. Build LSTM Model
model = Sequential([
    Embedding(max_words, 128, input_length=max_len),
    LSTM(128, return_sequences=False),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# 5. Train model
history = model.fit(X_train_seq, y_train, 
                    epochs=3, batch_size=128, 
                    validation_split=0.2, verbose=1)

# 6. Evaluate model
y_pred = (model.predict(X_test_seq) > 0.5).astype("int32")
print(classification_report(y_test, y_pred))

# 7. Test with new comment
def predict_comment(comment):
    seq = tokenizer.texts_to_sequences([clean_text(comment)])
    pad_seq = pad_sequences(seq, maxlen=max_len)
    pred = model.predict(pad_seq)
    return "Toxic" if pred > 0.5 else "Non-Toxic"

print(predict_comment("I hate you!"))
print(predict_comment("Have a great day!"))
