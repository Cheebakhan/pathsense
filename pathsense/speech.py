"""Audio output: Windows' built-in offline voice (SAPI) and a parking-sensor style 'sonar'.

Speech is asynchronous: say() returns at once, so the camera loop never waits for the voice.
Urgent cues use SAPI's 'purge' flag: they cut off whatever is being said. The planner makes sure
that one danger warning is never cut off by the next (see `saying_warning`).
"""
import threading
import time
from collections import deque

SVSF_ASYNC = 1
SVSF_PURGE = 2
SRSE_IS_SPEAKING = 2


class Speaker:
    def __init__(self, enabled: bool = True, rate: int = 1):
        self.enabled = enabled
        self.voice = None
        self.log = deque(maxlen=8)   # (clock time, text, urgent, reason) for the screen
        self._warning = False        # was the last thing we said a danger warning?
        try:
            import comtypes.client

            self.voice = comtypes.client.CreateObject("SAPI.SpVoice")
            self.voice.Rate = rate
        except Exception as exc:  # no voice available: we still print and show the cues
            print(f"[voice] unavailable ({exc}); cues will only be printed")

    @property
    def speaking(self) -> bool:
        """True from the moment say() hands text to the voice until it has all been spoken.
        (SAPI's RunningState alone says 'not speaking' for the first ~0.2 s while the voice
        starts up: longer than one camera frame.)"""
        if self.voice is None or not self.enabled:
            return False
        try:
            return not self.voice.WaitUntilDone(0)
        except Exception:
            try:
                return self.voice.Status.RunningState == SRSE_IS_SPEAKING
            except Exception:
                return False

    @property
    def saying_warning(self) -> bool:
        """True while a danger warning (say(..., warning=True)) is still being spoken."""
        return self._warning and self.speaking

    def say(self, text: str, urgent: bool = False, reason: str = "", warning: bool = False):
        """warning=True marks a danger warning from the planner, as opposed to an answer the user
        asked for. Both are urgent (they interrupt), but only a warning holds back the next warning."""
        self.log.appendleft((time.strftime("%H:%M:%S"), text, urgent, reason))
        print(f"[{'URGENT' if urgent else 'cue   '}] {text}   ({reason})" if reason else f"[cue   ] {text}")
        self._warning = warning
        if self.voice is not None and self.enabled:
            try:
                self.voice.Speak(text, SVSF_ASYNC | (SVSF_PURGE if urgent else 0))
            except Exception as exc:
                print(f"[voice] error: {exc}")

    def toggle(self):
        self.enabled = not self.enabled
        if not self.enabled and self.voice is not None:
            self.voice.Speak("", SVSF_ASYNC | SVSF_PURGE)
        return self.enabled


class Sonar:
    """Beeps faster and higher as the nearest obstacle straight ahead gets closer
    (like a car's parking sensor). Silent beyond `max_m`."""

    def __init__(self, enabled: bool = False, max_m: float = 3.0):
        self.enabled = enabled
        self.max_m = max_m
        self.distance = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_distance(self, d):
        self.distance = d

    def interval(self, d: float):
        """Seconds between beeps for distance d, or None for silence."""
        if d is None or d >= self.max_m:
            return None
        return 0.06 + max(d - 0.4, 0.0) * 0.32

    def _run(self):
        try:
            import winsound
        except ImportError:
            return
        while not self._stop.is_set():
            gap = self.interval(self.distance) if self.enabled else None
            if gap is None:
                time.sleep(0.1)
                continue
            freq = int(1400 - 250 * min(self.distance, 3.0))
            winsound.Beep(freq, 60)
            time.sleep(gap)

    def toggle(self):
        self.enabled = not self.enabled
        return self.enabled

    def close(self):
        self._stop.set()
