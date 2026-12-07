"""Text for spoken replies; never used as a source of scientific predictions."""
import random
import re

INTRO = {
    "age": ["Ooh, age from a voice? That's a tricky one. Let me guess!", "Hmm, let me make a careful guess!"],
    "emotion": ["Hmm, let me listen to the expression in your voice.", "Ooh, interesting! Let me take a guess."],
    "general": ["Hmm, interesting question!", "Let me think about that for a moment."],
}

def kind(question):
    if re.search(r"\b(age|how old|years old)\b", question, re.I):
        return "age"
    if re.search(r"\b(emotion|emotional|happy|sad|angry|mood|feeling)\b", question, re.I):
        return "emotion"
    return "general"

def intro(question):
    return random.choice(INTRO[kind(question)])

def answer(question, result, predictions):
    category = kind(question)
    if category == "emotion":
        emotion = (predictions.get("emotion") or {}).get("predicted_emotion")
        if emotion:
            return f"Hmm, my best guess is {emotion}. That's the vocal expression I detected. Did I get it right?"
    if category == "age":
        age = (predictions.get("age") or {}).get("estimated_age")
        if age is not None:
            return f"Okay, here's my guess! You sound around {round(float(age))} years old. It's only a rough estimate from your voice. Was I close?"
    text = result.get("answer", "")
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\bModel class scores:\s*\{[^}]*\}\.?", "", text, flags=re.I)
    return text[:1500]

def style(question, phase="answer"):
    if phase == "intro":
        return "surprised" if kind(question) in ("age", "emotion") else "neutral"
    return "happy" if kind(question) in ("age", "emotion") else "neutral"
