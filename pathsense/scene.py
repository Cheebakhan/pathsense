"""'What's around me?' - one spoken summary of the whole scene."""
from collections import Counter

from . import config as C
from .geometry import direction_words, distance_words

NUMBER_WORDS = {1: "a", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
                8: "eight", 9: "nine", 10: "ten"}


def plural(name: str, n: int) -> str:
    if n == 1:
        article = "an" if name[0] in "aeiou" else "a"
        return f"{article} {name}"
    word = C.PLURALS.get(name, name + ("es" if name.endswith(("s", "sh", "ch")) else "s"))
    return f"{NUMBER_WORDS.get(n, str(n))} {word}"


def join_words(parts) -> str:
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def describe_scene(dets, zones) -> str:
    seen = [d for d in dets if d.score >= 0.4]
    if not seen:
        return f"I can't see any objects I recognise. {zones.instruction}."
    counts = Counter(C.SPOKEN_NAMES.get(d.name, d.name) for d in seen)
    parts = [plural(n, k) for n, k in counts.most_common(6)]
    text = f"I can see {join_words(parts)}."
    big = [d for d in seen if d.name not in C.SMALL_OBJECTS and d.distance_m is not None]
    if big:
        n = min(big, key=lambda d: d.distance_m)
        name = C.SPOKEN_NAMES.get(n.name, n.name)
        text += f" The nearest is {plural(name, 1)}, {distance_words(n.distance_m)}, {direction_words(n.angle_deg)}."
    return f"{text} {zones.instruction}."
