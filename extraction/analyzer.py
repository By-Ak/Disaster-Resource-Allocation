import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(HERE, "disaster_model")   # train.py saves the model here

# ---------- number parsing ----------
_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}
_SCALE = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "lakhs": 100_000,
          "million": 1_000_000, "crore": 10_000_000, "crores": 10_000_000}
_WORD = "|".join(list(_UNITS) + list(_TENS) + list(_SCALE))
NUM = (r"(?:\d[\d,]*(?:\.\d+)?(?:\s?(?:thousand|million|k|lakhs?|crores?)\b)?"
       rf"|(?:{_WORD})(?:[\s-]+(?:and\s+)?(?:{_WORD}))*)")


def parse_number(s):
    s = s.lower().strip()
    m = re.match(r"^(\d[\d,]*(?:\.\d+)?)\s?(thousand|million|k|lakhs?|crores?)?$", s)
    if m:
        v = float(m.group(1).replace(",", ""))
        mult = {"thousand": 1000, "k": 1000, "lakh": 100_000, "lakhs": 100_000, "million": 1_000_000,
                "crore": 10_000_000, "crores": 10_000_000}.get(m.group(2), 1)
        return int(v * mult)
    total = cur = 0
    for w in re.split(r"[\s-]+", s):
        if w == "and":
            continue
        if w in _UNITS:
            cur += _UNITS[w]
        elif w in _TENS:
            cur += _TENS[w]
        elif w in _SCALE:
            cur = max(cur, 1) * _SCALE[w]
            if _SCALE[w] >= 1000:
                total += cur
                cur = 0
        else:
            return None
    return total + cur


# ---------- count extraction ----------
WORD_GROUPS = {
    "dead": r"killed|dead|died|deaths?|death toll|fatalities|bodies|perished|lives lost|casualties",
    "injured": r"injured|wounded|hurt|injuries",
    "need_rescue": r"trapped|stranded|need(?:s|ing)? (?:to be )?rescu(?:e|ed|ing)|"
                   r"awaiting rescue|waiting for rescue|requir(?:e|es|ing) rescue|stuck",
    "missing": r"missing|unaccounted for",
}
_LINK = (r"(?:\s+(?:has|have|had|now|rises|rise|rose|risen|climbs|climbed|reached|reaches|"
         r"to|of|at|is|was|stands|up))*\s*(?:at least|about|over|nearly|around|more than)?\s*")


def extract_counts(text):
    t = text.lower()
    out = {}
    for field, w in WORD_GROUPS.items():
        pats = [
            rf"\b({NUM})\s+(?:[a-z]+\s+){{0,3}}?(?:{w})\b",   # "45 people killed"
            rf"\b(?:{w}){_LINK}({NUM})\b",                      # "death toll rises to 45"
        ]
        vals = []
        for p in pats:
            for m in re.finditer(p, t):
                v = parse_number(m.group(1))
                if v is not None and v < 1_000_000_000:
                    vals.append(v)
        out[field] = max(vals) if vals else None
    return out


# ---------- supplies ----------
SUPPLY_TERMS = {
    "water": r"drinking water|clean water|water|bottled water",
    "food": r"food|rice|bread|meals?|rations?|baby food|formula",
    "shelter": r"shelter|tents?|housing|roof",
    "blankets": r"blankets?|bedding",
    "clothing": r"clothes|clothing|jackets?|warm clothes",
    "medicine": r"medicines?|medical supplies|first aid|bandages?|insulin|antibiotics|oxygen",
    "boats": r"boats?|life jackets?|rafts?",
    "fuel_power": r"fuel|petrol|diesel|generators?|power banks?|batteries|electricity",
    "hygiene": r"sanitary|hygiene|toilets?|soap|masks?|sanitizer",
    "rescue_equipment": r"rescue teams?|ndrf|sdrf|army|navy|air force|excavators?|cranes?|sniffer dogs|ambulances?|helicopters?",
    "blood": r"blood donors?|blood",
}
_NEED_CUE = re.compile(r"\b(need|needs|needed|urgent|urgently|require|requires|required|shortage|"
                       r"running out|send|please send|lack|no |without|request|donate|donations?)\b")


def extract_supplies(text):
    t = text.lower()
    if not _NEED_CUE.search(t):
        return []
    return [k for k, p in SUPPLY_TERMS.items() if re.search(rf"\b(?:{p})\b", t)]


# ---------- disaster type (keyword fallback; the trained model adds to this) ----------
TYPE_TERMS = {
    "floods": r"floods?|flooding|flooded|inundat\w+|overflow\w*|submerged",
    "earthquake": r"earthquakes?|quakes?|tremors?|magnitude",
    "landslide": r"landslides?|landslips?|mudslides?",
    "cyclone": r"cyclones?|hurricanes?|typhoons?",
    "cloudburst": r"cloudbursts?",
    "fire": r"wildfires?|forest fires?|blaze",
    "building_collapse": r"building collapses?|collapsed building|building collapsed",
    "tsunami": r"tsunamis?",
    "storm": r"storms?|thunderstorms?|lightning",
}


def extract_types(text):
    t = text.lower()
    return [k for k, p in TYPE_TERMS.items() if re.search(rf"\b(?:{p})\b", t)]


# ---------- road access (feeds the allocation simulator's road_access) ----------
_ROAD_PARTLY = re.compile(r"\bpartial(?:ly)?\s+(?:blocked|cut|closed)|\bone lane\b|\bpartly\s+(?:blocked|open)")
_ROAD_BLOCKED = re.compile(
    r"\b(?:roads?|highways?|bridges?)\b[^.]{0,35}\b(?:blocked|cut off|washed away|submerged|impassable|closed|collapsed)\b"
    r"|\b(?:blocked|cut off|impassable)\b[^.]{0,20}\b(?:roads?|highways?)\b"
    r"|\bno road access\b|\b(?:villages?|areas?|town)s?\b[^.]{0,20}\b(?:cut off|inaccessible)\b")


def extract_road_status(text):
    """'blocked', 'partly' or None (not mentioned). None means unknown, NOT open."""
    t = text.lower()
    if _ROAD_PARTLY.search(t):
        return "partly"
    if _ROAD_BLOCKED.search(t):
        return "blocked"
    return None


# ---------- location ----------
_nlp = None


def extract_locations(text):
    global _nlp
    if _nlp is None:
        import spacy
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            raise RuntimeError("Run: python -m spacy download en_core_web_sm")
    seen, locs = set(), []
    for ent in _nlp(text).ents:
        if ent.label_ in ("GPE", "LOC", "FAC") and ent.text.lower() not in seen:
            seen.add(ent.text.lower())
            locs.append(ent.text)
    return locs


# ---------- main class ----------
SUPPLY_LABELS = {"water": "water", "food": "food", "shelter": "shelter",
                 "clothing": "clothing", "medical_products": "medicine"}
TYPE_LABELS = ["floods", "storm", "fire", "earthquake"]


class DisasterAnalyzer:
    def __init__(self, model_dir=DEFAULT_MODEL_DIR, threshold=0.5, use_model=True):
        self.threshold = threshold
        self.model = None
        if use_model and os.path.isdir(model_dir):
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
            self.labels = json.load(open(os.path.join(model_dir, "labels.json")))

    def _scores(self, text):
        enc = self.tok(text, truncation=True, max_length=128, return_tensors="pt")
        with self.torch.no_grad():
            p = self.torch.sigmoid(self.model(**enc).logits)[0].tolist()
        return dict(zip(self.labels, p))

    def analyze(self, text):
        counts = extract_counts(text)
        supplies = set(extract_supplies(text))
        scores, types, related = {}, [], None
        if self.model is not None:
            scores = self._scores(text)
            related = scores["related"] >= self.threshold
            types = [l for l in TYPE_LABELS if scores[l] >= self.threshold]
            for lab, name in SUPPLY_LABELS.items():
                if scores[lab] >= self.threshold and scores["request"] >= self.threshold:
                    supplies.add(name)
        has_numbers = any(v is not None for v in counts.values())
        return {
            "is_disaster": bool(related) or has_numbers if related is not None else has_numbers,
            "disaster_types": sorted(set(types) | set(extract_types(text))),
            **counts,
            "road_status": extract_road_status(text),
            "supplies_needed": sorted(supplies),
            "locations": extract_locations(text),
            "scores": {k: round(v, 3) for k, v in scores.items()},
        }


if __name__ == "__main__":
    a = DisasterAnalyzer()
    for s in [
        "Earthquake in Gaziantep, 45 dead, 120 injured, 30 people trapped. Urgently need blankets and water",
        "Death toll rises to 1,200 in Sylhet floods; two hundred stranded, send boats and food",
        "ten people killed and twenty five missing after landslide near Pune",
    ]:
        print(json.dumps(a.analyze(s), indent=2))
