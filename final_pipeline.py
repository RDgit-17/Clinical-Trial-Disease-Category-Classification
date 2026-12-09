import pickle

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# =====================================================================
#                       PART 1: TEXT CLEANING
# =====================================================================

# Download the NLTK word lists (only downloads the first time)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

# Stop words = very common words ("the", "is", "and") with no useful meaning
stop_words = set(stopwords.words("english"))
# Words found in almost every clinical trial, so they cannot tell diseases apart
stop_words.update(["study", "trial", "patient", "participant", "subject",
                   "will", "also", "may", "group", "using", "used"])

# Lemmatizer: reduces a word to its base form ("patients" -> "patient")
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = str(text).lower()                                     # 1. lowercase
    text = "".join(ch if ch.isalpha() else " " for ch in text)   # 2. keep only letters
    words = text.split()                                         # 3. tokenization: split into words
    words = [w for w in words if w not in stop_words and len(w) > 2]   # 4. remove stop words
    words = [lemmatizer.lemmatize(w) for w in words]             # 5. lemmatization
    words = [w for w in words if w not in stop_words]            # 6. remove stop words again ("patients" -> "patient")
    return " ".join(words)                                       # 7. join the words back into one text


# =====================================================================
#                   PART 2: LOAD THE SAVED MODEL
# =====================================================================

with open("models/model.pkl", "rb") as f:
    saved = pickle.load(f)

tfidf = saved["tfidf"]        # turns text into numbers
model = saved["model"]        # the trained classifier
encoder = saved["encoder"]    # turns numbers back into disease names


# =====================================================================
#                   PART 3: PREDICTION FUNCTION
# =====================================================================

def predict_disease(text):
    cleaned = clean_text(text)                          # 1. clean the text the same way as training
    vector = tfidf.transform([cleaned])                 # 2. text -> numbers (transform only, never fit again!)
    number = model.predict(vector)[0]                   # 3. the model predicts a number
    return encoder.inverse_transform([number])[0]       # 4. number -> disease name
