from zipfile import ZipFile
dataset="/content/sms+spam+collection.zip"
with ZipFile(dataset,"r") as zf:
    zf.extractall()

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

ds = pd.read_csv('/content/SMSSpamCollection', sep='\t', names=['label', 'message'])
list1 = ["#", "$", "%", "^", "&", "*", "@", "!", "(", ")",".",",","?"]
ds['label'] = ds['label'].map({'ham': 0, 'spam': 1})
ds['label'] = ds['label'].astype(int)
ds['message'] = ds['message'].apply(lambda msg: msg.lower())
for char in list1:
    ds['message'] = ds['message'].apply(lambda msg: msg.replace(char, ''))

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Flatten, Dense
from sklearn.model_selection import train_test_split

max_words = 10000 
max_len = 100   
vocab_size = max_words
embedding_dim = 16
tokenizer = Tokenizer(num_words=max_words, oov_token="<unk>")
tokenizer.fit_on_texts(ds['message'])
sequences = tokenizer.texts_to_sequences(ds['message'])
padded_sequences = pad_sequences(sequences, maxlen=max_len)
X_train, X_test, y_train, y_test = train_test_split(padded_sequences, ds['label'], test_size=0.2, random_state=42)

model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_len),
    Flatten(),
    Dense(10, activation="relu"),
    Dense(1, activation="sigmoid") 
])

model.compile(optimizer="adam",
              loss="binary_crossentropy", 
              metrics=["accuracy"])


print("\nTraining the model...")
model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_data=(X_test, y_test)
)

def predict_message(message_text):
    cleaned_message = message_text.lower()
    for char in list1:
        cleaned_message = cleaned_message.replace(char, '')
    sequence = tokenizer.texts_to_sequences([cleaned_message])
    padded_sequence = pad_sequences(sequence, maxlen=max_len)
    prediction = model.predict(padded_sequence)[0][0]
    label = "spam" if prediction > 0.005 else "ham"
    return label, prediction

user_message = input("Enter message: ")
prediction_result = predict_message(user_message)
print(f"The message is predicted as: {prediction_result}")