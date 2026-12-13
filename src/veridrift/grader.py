import re
import string

_REFUSAL = re.compile(
    r"\b(i\s+(can'?t|cannot|don'?t know|do not know)|i'?m not sure|as an ai)\b",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    text = text.strip().lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()


def grade(prediction: str, gold: str, aliases: list[str] | None = None) -> dict:
    """Exact match after normalize. On miss, set a cheap why code."""
    targets = [gold, *(aliases or [])]
    pred_norm = normalize(prediction)
    gold_norms = [normalize(t) for t in targets if t]

    if pred_norm and pred_norm in gold_norms:
        return {"correct": True, "why": None}

    if not pred_norm:
        why = "empty"
    elif _REFUSAL.search(prediction):
        why = "refusal"
    elif any(g and g in pred_norm for g in gold_norms):
        why = "format"
    else:
        why = "mismatch"

    return {"correct": False, "why": why}
