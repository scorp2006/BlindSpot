"""Understanding requests: local intents first, the cloud VLM for the rest."""
import base64
import re

import cv2
import requests

from blindspot import config

STOPWORDS = r"(?:(?:my|the|a|an|our|your|any)\s+)?"
INTENTS = [
    ("stop", r"^(?:please )?(?:stop|cancel|end)(?: (?:navigation|navigating|guiding|guidance|directions?|route))?(?: me)?$"),
    ("back", r"\b(?:take|guide|lead|bring|navigate) me back\b|\bback to (?:the )?(?:start|where i started)\b"),
    ("remember", rf"\b(?:remember|save|mark) (?:this|here|this place|this spot) (?:as|is) {STOPWORDS}(?P<x>.+)$"),
    ("go", rf"\b(?:take|guide|lead|bring|navigate|walk|direct) (?:me )?to {STOPWORDS}(?P<x>.+)$"),
    ("go", rf"\bhow (?:do|can) i (?:get|go) to {STOPWORDS}(?P<x>.+)$"),
    ("where", rf"\bwhere(?:'s| is| are| did i (?:leave|put|keep)| have i (?:left|put)) {STOPWORDS}(?P<x>.+)$"),
    ("where", rf"\b(?:find|locate|have you seen|did you see) {STOPWORDS}(?P<x>.+)$"),
    ("list", r"\bwhat (?:do|can|have) you (?:remember|seen|know)\b|\bwhat(?:'s| is) around me\b"),
]


def intent(text):
    """(name, argument) for requests we can answer locally, else (None, '')."""
    t = re.sub(r"[^\w\s']", "", text.lower()).strip()
    t = re.sub(r"\s*(?:please|now|for me)$", "", t)
    if re.search(r"\bwhere (?:am i|are we)\b", t):
        return None, ""
    for name, pattern in INTENTS:
        m = re.search(pattern, t)
        if m:
            return name, (m.groupdict().get("x") or "").strip()
    return None, ""


def build_prompt(facts, question, handled, recent):
    lines = [
        "You are the eyes of a blind person wearing this camera. Talk to them as 'you'. "
        "Never say 'the image' or 'the photo'. Their own hands may be visible; ignore them.",
        f"Measured by sensors (distances in metres): {facts or 'nothing recognised'}.",
        "Describe only what you really see. If unsure, say so.",
    ]
    if question:
        lines.append(f'They ask: "{question}" Answer directly in one or two short sentences. '
                     "If it is about text, read it out exactly.")
    else:
        if handled:
            lines.append(f"They were already warned about: {', '.join(handled)}. Do not mention these.")
        if recent:
            lines.append("Already said, do not repeat: " + " | ".join(recent))
        lines.append("In ONE sentence under 20 words, say what kind of place this is or what is "
                     "happening. If there is nothing new worth saying, reply exactly NOTHING.")
    return "\n".join(lines)


def ask(frame, facts="", question="", handled=(), recent=()):
    """One spoken reply. '' means stay silent. Never raises."""
    if not config.VLM_KEY:
        return "The cloud assistant is not set up yet." if question else ""
    jpg = base64.b64encode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()
    try:
        r = requests.post(
            config.VLM_URL, timeout=config.VLM_TIMEOUT,
            headers={"Authorization": f"Bearer {config.VLM_KEY}"},
            json={"model": config.VLM_MODEL, "max_tokens": 140, "temperature": 0.2,
                  # Reasoning would use up the token budget and return empty text.
                  "chat_template_kwargs": {"enable_thinking": False},
                  "messages": [{"role": "user", "content": [
                      {"type": "text", "text": build_prompt(facts, question, handled, recent)},
                      {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpg}"}}]}]})
        r.raise_for_status()
        text = (r.json()["choices"][0]["message"]["content"] or "").strip()
    except Exception as e:
        print(f"[vlm] {type(e).__name__}: {str(e)[:200]}")
        return "Sorry, I could not reach the cloud assistant." if question else ""
    if text.upper().strip(" .!") in ("", "NOTHING"):
        return "Sorry, I couldn't make that out. Please ask again." if question else ""
    return text
