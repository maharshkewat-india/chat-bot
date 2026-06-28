import os
import re
import pickle
import numpy as np
import json
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_file = os.path.join(BASE_DIR, 'Chatbot_model.pkl')
try:
    model = pickle.load(open(model_file, 'rb'))
except FileNotFoundError:
    model = pickle.load(open(os.path.join(BASE_DIR, 'chatbot_model.pkl'), 'rb'))

with open(os.path.join(BASE_DIR, 'intents.json'), 'r', encoding='utf-8') as json_file:
    intents = json.load(json_file)
try:
    words = pickle.load(open(os.path.join(BASE_DIR, 'words.pkl'),'rb'))
except FileNotFoundError:
    words = pickle.load(open(os.path.join(BASE_DIR, 'Words.pkl'),'rb'))
try:
    classes = pickle.load(open(os.path.join(BASE_DIR, 'classes.pkl'),'rb'))
except FileNotFoundError:
    classes = pickle.load(open(os.path.join(BASE_DIR, 'Classes.pkl'),'rb'))


def clean_up_sentence(sentence):
    # tokenize the pattern - splitting words into array
    sentence_words = tokenize(sentence)
    return sentence_words


# return bag of words array: 0 or 1 for words that exist in sentence
def bag_of_words(sentence, words, show_details=True):
    # tokenizing patterns
    sentence_words = clean_up_sentence(sentence)
    # bag of words - vocabulary matrix
    bag = [0]*len(words)  
    for s in sentence_words:
        for i,word in enumerate(words):
            if word == s: 
                # assign 1 if current word is in the vocabulary position
                bag[i] = 1
                if show_details:
                    print ("found in bag: %s" % word)
    return(np.array(bag))

def predict_class(sentence):
    p = bag_of_words(sentence, words, show_details=False)
    if hasattr(model, 'predict_proba'):
        res = model.predict_proba(np.array([p]))[0]
    else:
        pred = model.predict(np.array([p]))[0]
        res = [0.0] * len(classes)
        res[pred] = 1.0
    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []
    for r in results:
        return_list.append({"intent": classes[r[0]], "probability": str(r[1])})
    return return_list

def getResponse(ints, intents_json):
    if not ints:
        return "I didn't understand that. Please try again."
    tag = ints[0]['intent']
    list_of_intents = intents_json['intents']
    for i in list_of_intents:
        if i['tag'] == tag:
            return random.choice(i['responses'])
    return "I didn't understand that. Please try again."


#Creating tkinter GUI
import tkinter
from tkinter import *

def send(event=None):
    msg = EntryBox.get("1.0",'end-1c').strip()
    EntryBox.delete("1.0",END)

    if msg != '':
        ChatBox.config(state=NORMAL)
        ChatBox.insert(END, "You: " + msg + '\n\n')
        ChatBox.config(foreground="#446665", font=("Verdana", 12 ))

        ints = predict_class(msg)
        res = getResponse(ints, intents)

        ChatBox.insert(END, "Bot: " + res + '\n\n')
        ChatBox.config(state=DISABLED)
        ChatBox.yview(END)
    return "break"


root = Tk()
root.title("Chatbot")
root.geometry("400x500")
root.resizable(width=FALSE, height=FALSE)

#Create Chat window
ChatBox = Text(root, bd=0, bg="white", height="8", width="50", font="Arial",)

ChatBox.config(state=DISABLED)

#Bind scrollbar to Chat window
scrollbar = Scrollbar(root, command=ChatBox.yview, cursor="heart")
ChatBox['yscrollcommand'] = scrollbar.set

#Create Button to send message
SendButton = Button(root, font=("Verdana",12,'bold'), text="Send", width="12", height=5,
                    bd=0, bg="#f9a602", activebackground="#3c9d9b",fg='#000000',
                    command= send )

#Create the box to enter message
EntryBox = Text(root, bd=0, bg="white",width="29", height="5", font="Arial")
EntryBox.bind("<Return>", send)
EntryBox.focus()

#Place all components on the screen
scrollbar.place(x=376,y=6, height=386)
ChatBox.place(x=6,y=6, height=386, width=370)
EntryBox.place(x=128, y=401, height=90, width=265)
SendButton.place(x=6, y=401, height=90)

root.mainloop()