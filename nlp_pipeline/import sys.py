import sys
from config import Config
import importlib
import traceback

def check_import(name):
    try:
        m = importlib.import_module(name)
        print(f"✅ {name} import OK")
        return True
    except Exception:
        print(f"❌ {name} import FAILED")
        traceback.print_exc()
        return False

def main():
    print("Checking core packages and model...")
    ok = True
    ok &= check_import("spacy")
    ok &= check_import("torch")
    ok &= check_import("transformers")
    ok &= check_import("openai")
    print(f"\nspaCy model to load: {Config.MODEL.SPACY_MODEL}")
    try:
        import spacy
        nlp = spacy.load(Config.MODEL.SPACY_MODEL)
        print(f"✅ spaCy model '{Config.MODEL.SPACY_MODEL}' loaded")
    except Exception as e:
        print(f"❌ spaCy model load failed: {e}")
    print(f"OPENAI_API_KEY set: {'YES' if Config.API.OPENAI_API_KEY else 'NO'}")

if __name__ == '__main__':
    main()