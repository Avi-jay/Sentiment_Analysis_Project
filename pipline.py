import numpy as np
import pandas as pd
import re
import string
import pickle
from nltk.stem import PorterStemmer

#load model
with open('static/model/model.pickle', 'rb') as f:
    model = pickle.load(f)

#load stop_words
with open('static/model/corpora/stopwords/english', 'r') as file:
    sw = file.read().splitlines()

#load tokens
vocab = pd.read_csv('static/model/vocabulary.txt', header=None)
tokens = vocab[0].tolist()

def remove_punctuations(text):
    for punctuation in string.punctuation:
        text = text.replace(punctuation, '')
    return text

ps = PorterStemmer()

def preprocessing(text):
        data = pd.DataFrame([text], columns=['tweet'])
        data["tweet"] = data["tweet"].apply(lambda x:" ".join(x.lower() for x in x.split()))
        data["tweet"] = data["tweet"].apply(lambda x:" ".join(re.sub(r'^https?:\/\/.*[\r\n]*', '', x,flags=re.MULTILINE) for x in x.split()))
        data['tweet'] = data['tweet'].apply(remove_punctuations)
        data['tweet'] = data['tweet'].str.replace(r'\d+', '', regex=True)
        data['tweet'] = data['tweet'].apply(lambda x: " ".join(x for x in x.split() if x not in sw))
        data['tweet'] = data['tweet'].apply(lambda x: " ".join(ps.stem(x) for x in x.split()))
        return data["tweet"]



def vectorizer(ds):
    vectorized_lst = []
    for sentence in ds:
        sentence_words = set(sentence.split())
        sentence_lst = np.zeros(len(tokens), dtype=np.float32)
        for i, word in enumerate(tokens):
            if word in sentence_words:
                sentence_lst[i] = 1
        vectorized_lst.append(sentence_lst)
    return np.asarray(vectorized_lst, dtype=np.float32)


def get_prediction(vectorized_text):
    prediction = model.predict(vectorized_text)
    if prediction == 1 :
        return 'negative'
    else:
        return 'positive'
    


