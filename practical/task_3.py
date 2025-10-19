# nlp_spacy_ner_sentiment.py
import spacy
from spacy import displacy
import pandas as pd

# Ensure you have installed en_core_web_sm:
# pip install spacy
# python -m spacy download en_core_web_sm

nlp = spacy.load("en_core_web_sm")

reviews = [
    "I love the Apple iPhone 12 — the camera is amazing and battery life is solid. Highly recommend!",
    "Terrible experience with Samsung Galaxy - the phone overheats and shuts down randomly.",
    "The Sony WH-1000XM4 headphones have the best noise cancelling I've used. Worth every penny.",
    "I returned the Bose QuietComfort for poor fit. Sound quality is okay but not great for the price.",
]

positive_words = set(["love","amazing","recommend","best","worth","good","great","comfortable","excellent","fast","precise"])
negative_words = set(["terrible","overheats","shuts","returned","poor","broken","disappointed","broke","not","bad","randomly","didn't","didnt"])

def rule_sentiment(text):
    txt = text.lower()
    pos = sum(txt.count(w) for w in positive_words)
    neg = sum(txt.count(w) for w in negative_words)
    if pos > neg:
        return "positive"
    elif neg > pos:
        return "negative"
    else:
        return "neutral"

results = []
for r in reviews:
    doc = nlp(r)
    ents = [(ent.text, ent.label_) for ent in doc.ents]
    sent = rule_sentiment(r)
    results.append({"review": r, "entities": ents, "sentiment": sent})

df = pd.DataFrame(results)
print(df.to_string(index=False))
