"""Who may speak, and when. The rules:

1. An obstacle alert is instant, local, and interrupts any other speech.
2. Once alerted, the VLM may not bring that object up again unprompted, and a
   scene description already on its way when the alert fired is thrown away.
3. The VLM gets one frame per SCENE_EVERY_S, held back while an obstacle is near.
   It speaks only if it finds something worth saying and a second check agrees.
4. A question always gets a frame and an answer.
"""
import re
import time
from dataclasses import dataclass

from blindspot import config


@dataclass
class Hazard:
    label: str
    dist: float
    bearing: float = 0.0
    head_height: bool = False
    way: str = ""                   # side the map shows as walkable

    def text(self):
        art = "an" if self.label[0] in "aeiou" else "a"
        if self.head_height:
            way = "at head height"
        elif abs(self.bearing) < 12:
            way = "ahead"
        else:
            way = f"ahead, on your {'right' if self.bearing > 0 else 'left'}"
        if self.head_height or self.dist < 0.8:
            out = f"Your {self.way} looks clear." if self.way else "Turn slowly to find a way."
            return f"Stop! {art.capitalize()} {self.label} {way}. {out}"
        return f"Careful, {art} {self.label} {way}." + (f" Your {self.way} looks clear." if self.way else "")


class SpeechPolicy:
    def __init__(self, clock=time.time):
        self.clock = clock
        self.epoch = 0                  # bumped to invalidate scene replies in flight
        self.last_scene = clock()       # so the first description comes after one period
        self.last_alert = -1e9
        self.scene_busy = False
        self._alerted = {}              # label -> [last time in view, distance alerted at]
        self._handled = {}              # label -> time of alert

    def alert(self, hazard):
        """Text to speak now, or None if the user already knows."""
        if hazard is None:
            return None
        now, known = self.clock(), self._alerted.get(hazard.label)
        fresh = known is None or now - known[0] > config.ALERT_FORGET_S
        closer = known is not None and hazard.dist < 0.55 * known[1]
        if not fresh and not closer:
            # Backing off re-arms the close-up warning for the next approach.
            known[0], known[1] = now, max(known[1], hazard.dist)
            return None
        self._alerted[hazard.label] = [now, hazard.dist]
        self._handled[hazard.label] = now
        self.epoch += 1
        self.last_alert = now
        return hazard.text()

    def scene_due(self, hazard, navigating=False):
        """True when an unprompted frame should go to the VLM."""
        if hazard is not None or navigating or self.scene_busy:
            return False
        # Alerts only delay a look. Restarting the timer kept the VLM silent in a cluttered room.
        if self.clock() - self.last_scene < config.SCENE_EVERY_S or self.clock() - self.last_alert < 4:
            return False
        self.last_scene, self.scene_busy = self.clock(), True
        return True

    def question_asked(self):
        """A question outranks any scene description on its way."""
        self.epoch += 1
        self.last_scene = self.clock()

    def handled(self):
        now = self.clock()
        return [k for k, t in self._handled.items() if now - t < config.HANDLED_S]

    def scene_reply(self, text, epoch, kind=""):
        """Filter an unprompted VLM reply. Returns text to speak, or None."""
        self.scene_busy = False
        if epoch != self.epoch or not text:
            return None
        # Being warned about a person in the way should not hide what that person is doing.
        off = [k for k in self.handled() if not (k == "person" and kind in ("danger", "disturbing", "friendly"))]
        keep = [s for s in re.split(r"(?<=[.!?])\s+", text)
                if not any(re.search(rf"\b{re.escape(k)}s?\b", s, re.I) for k in off)]
        return " ".join(keep) or None
