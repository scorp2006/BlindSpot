"""Understanding requests: local intents first, the cloud VLM for the rest."""
import base64
import json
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


EYES = ("You are the eyes of a blind person wearing this camera. Talk to them as 'you'. "
        "Never say 'the image' or 'the photo'. Their own hands may be visible; ignore them.")
WORTH = {"danger", "disturbing", "friendly", "useful"}


def build_prompt(facts, question, recent=()):
    lines = [EYES, f"Measured by sensors (distances in metres): {facts or 'nothing recognised'}.",
             "Describe only what you really see. If unsure, say so."]
    if recent:
        lines.append("Conversation so far, oldest first; the question may follow up on it:\n" + "\n".join(recent))
    lines.append(f'They ask: "{question}" Answer directly in one or two short sentences. '
                 "If it is about text, read it out exactly.")
    return "\n".join(lines)


def _call(frame, prompt, max_tokens=140):
    jpg = base64.b64encode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()
    r = requests.post(
        config.VLM_URL, timeout=config.VLM_TIMEOUT,
        headers={"Authorization": f"Bearer {config.VLM_KEY}"},
        json={"model": config.VLM_MODEL, "max_tokens": max_tokens, "temperature": 0.2,
              # Reasoning would use up the token budget and return empty text.
              "chat_template_kwargs": {"enable_thinking": False},
              "messages": [{"role": "user", "content": [
                  {"type": "text", "text": prompt},
                  {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpg}"}}]}]})
    r.raise_for_status()
    return (r.json()["choices"][0]["message"]["content"] or "").strip()


def ask(frame, facts="", question="", recent=()):
    """The spoken answer to a question. Never raises."""
    if not config.VLM_KEY:
        return "The cloud assistant is not set up yet."
    try:
        return _call(frame, build_prompt(facts, question, recent)) or "Sorry, I couldn't make that out. Please ask again."
    except Exception as e:
        print(f"[vlm] {type(e).__name__}: {str(e)[:200]}")
        return "Sorry, I could not reach the cloud assistant."


def _json(text):
    m = re.search(r"\{.*\}", text, re.S)
    d = json.loads(m.group(0)) if m else {}
    return d if isinstance(d, dict) else {}


def look(frame, facts="", handled=(), recent=(), call=_call):
    """Nobody asked, so is anything here worth saying? Never raises.

    The model first judges the frame. Only if it finds something does a second,
    sceptical pass check that it is true and needed. Any doubt means silence.
    Returns dict(say, kind, why), where `say` is "" for silence.
    """
    out = dict(say="", kind="", why="")
    if not config.VLM_KEY and call is _call:
        return dict(out, why="no key")
    known = (f"Already warned about: {', '.join(handled) or 'nothing'}. Already said: {' | '.join(recent) or 'nothing'}. "
             "Do not bring these up again.")
    try:
        d = _json(call(frame, f"""{EYES}
Measured by sensors (distances in metres): {facts or 'nothing recognised'}.
{known}
Decide what, if anything, a blind person would want to be told right now without asking. Kinds:
danger: fire, smoke, traffic, a drop, stairs, broken glass, a threatening person or animal
disturbing: someone hurt, crying, fighting, arguing or in distress
friendly: someone smiling or waving at them, offering a hand, celebrating, playing, a friendly animal
useful: they have entered a new kind of place, or an important sign
ordinary: anything else, such as furniture or people going about their day
For a sign, say what the sign says, for example: A sign says wet floor.
Most views are ordinary. Reply with JSON only:
{{"kind": "...", "sentence": "one calm, warm sentence under 20 words, or empty if ordinary"}}"""))
        out["kind"], text = str(d.get("kind", "")).lower(), str(d.get("sentence", "")).strip()
        if out["kind"] not in WORTH or not text:
            return dict(out, why="nothing worth saying")
        v = _json(call(frame, f"""You check messages before they are spoken to a blind person wearing this camera. Be sceptical.
Message: "{text}" (reported as {out['kind']})
{known}
true: is every detail clearly visible in this view, with nothing guessed? Reporting what a readable sign says is true.
needed: would they really want to be interrupted by this now, and is it new to them? Warnings, people in distress and people being friendly to them are needed.
Reply with JSON only: {{"true": true or false, "needed": true or false, "reason": "a few words"}}""", 80))
        out["why"] = str(v.get("reason", ""))[:120]
        if v.get("true") is True and v.get("needed") is True:
            return dict(out, say=text)
        return dict(out, why=f"rejected: {text} ({out['why']})")
    except Exception as e:
        print(f"[vlm] {type(e).__name__}: {str(e)[:200]}")
        return dict(out, why=type(e).__name__)
