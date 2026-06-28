# Chat Bot

This repository contains a simple chatbot implementation using TensorFlow/Keras and a Tkinter GUI.

## Files

- `Train_chatbot.py` - train the chatbot model from `intents.json` and save model files.
- `Gui_Chatbot.py` - run the chatbot GUI and interact with the trained model.
- `intents.json` - intent definitions and responses.
- `Chatbot_model.h5` - trained Keras model (if available).
- `Words.pkl` / `words.pkl` - saved vocabulary.
- `Classes.pkl` / `classes.pkl` - saved intent classes.

## Setup

1. Install dependencies:

```bash
pip install tensorflow nltk
```

2. Run training:

```bash
python Train_chatbot.py
```

3. Run the GUI:

```bash
python Gui_Chatbot.py
```

## Notes

- `Gui_Chatbot.py` locates model and data files relative to its script directory.
- The model training script saves files into the repository directory.
- `README.md` is provided for GitHub repository documentation.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
