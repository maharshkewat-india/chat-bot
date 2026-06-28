import os
import re
import numpy as np
import random
import json
import pickle
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

words=[]
classes = []
documents = []
ignore_letters = ['!', '?', ',', '.']
with open(os.path.join(BASE_DIR, 'intents.json'), 'r', encoding='utf-8') as intents_file:
    intents = json.load(intents_file)

for intent in intents['intents']:
    for pattern in intent['patterns']:
        # tokenize each word
        word = tokenize(pattern)
        words.extend(word)
        # add documents in the corpus
        documents.append((word, intent['tag']))
        # add to our classes list
        if intent['tag'] not in classes:
            classes.append(intent['tag'])
print(documents)
# lower each word and remove duplicates
words = [w.lower() for w in words if w not in ignore_letters]
words = sorted(list(set(words)))
# sort classes
classes = sorted(list(set(classes)))
# documents = combination between patterns and intents
print (len(documents), "documents")
# classes = intents
print (len(classes), "classes", classes)
# words = all words, vocabulary
print (len(words), "unique lemmatized words", words)

pickle.dump(words, open(os.path.join(BASE_DIR, 'words.pkl'), 'wb'))
pickle.dump(classes, open(os.path.join(BASE_DIR, 'classes.pkl'), 'wb'))

# create our training data
training = []
# training set, bag of words for each sentence
for doc in documents:
    bag = []
    pattern_words = [word.lower() for word in doc[0]]
    for word in words:
        bag.append(1) if word in pattern_words else bag.append(0)
    training.append([bag, classes.index(doc[1])])

# shuffle our features
random.shuffle(training)
training = np.array(training, dtype=object)
train_x = np.array(list(training[:,0]))
train_y = np.array(list(training[:,1])).astype(int)
print("Training data created")

# Train a scikit-learn classifier using bag-of-words features
model = MultinomialNB()
model.fit(train_x, train_y)

# save model
model_path = os.path.join(BASE_DIR, 'Chatbot_model.pkl')
pickle.dump(model, open(model_path, 'wb'))

print("model created")