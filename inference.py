from functools import lru_cache
import torch
from transformers import MarianTokenizer, MarianMTModel

MODEL_NAME = "szinja/english-xhosa-model"


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the translation model once."""
    tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
    model = MarianMTModel.from_pretrained(MODEL_NAME)
    model.eval()

    return tokenizer, model


def translate(text):
    """Translate English text into isiXhosa."""
    if not text or not text.strip():
        return ""

    tokenizer, model = load_model()

    inputs = tokenizer(
        text.strip(), return_tensors="pt", truncation=True, max_length=128
    )

    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=128)

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


if __name__ == "__main__":
    while True:
        text = input("Enter English sentence (or exit): ")

        if text.strip().lower() == "exit":
            break

        print("Translation:", translate(text))
