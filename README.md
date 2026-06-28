# Chat Bot

This repository contains a simple chatbot implementation using a bag-of-words model, `scikit-learn`, and a Tkinter GUI.

## Files

- `Train_chatbot.py` - trains the chatbot model from `intents.json` and saves the trained model.
- `Gui_Chatbot.py` - runs the chatbot GUI and interacts with the trained model.
- `Intents.json` - intent definitions and responses.
- `Chatbot_model.pkl` - trained scikit-learn model file generated after training.
- `words.pkl` / `Words.pkl` - saved vocabulary.
- `classes.pkl` / `Classes.pkl` - saved intent classes.

## Setup

1. Install dependencies:

```bash
pip install scikit-learn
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
