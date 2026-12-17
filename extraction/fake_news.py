import random
from datetime import datetime, timedelta, timezone

PLACES = [("Guwahati", "Assam"), ("Wayanad", "Kerala"), ("Chamoli", "Uttarakhand"), ("Puri", "Odisha"),
          ("Patna", "Bihar"), ("Kullu", "Himachal Pradesh"), ("Chennai", "Tamil Nadu"),
          ("Bhuj", "Gujarat"), ("Siliguri", "West Bengal"), ("Nashik", "Maharashtra"),
          ("Imphal", "Manipur"), ("Surat", "Gujarat")]

SUPPLIES = ["drinking water", "food packets", "tents", "blankets", "medicines", "boats",
            "generators", "baby food", "first aid kits"]

# each template: headline + body. {dead} {inj} {resc} are filled with phrases like "12" or "twelve".
TEMPLATES = {
    "flood": [
        ("Floods hit {place}, {state}: {dead} dead, {resc} people stranded",
         "Heavy rain has submerged low-lying areas. {inj} injured so far. NDRF boats are out; residents urgently need {s1} and {s2}."),
        ("Rivers overflow in {place}; {dead} killed as water enters homes",
         "At least {resc} people trapped on rooftops, officials said. Relief camps in {state} need {s1}."),
    ],
    "earthquake": [
        ("Earthquake of magnitude {mag} strikes near {place}, {dead} dead",
         "{resc} people trapped under rubble in {state}. {inj} injured. Rescue teams require excavators; shelter and {s1} needed."),
    ],
    "landslide": [
        ("Landslide buries homes in {place}, {state}; {dead} dead, {resc} missing",
         "Army and SDRF teams are searching for people trapped under debris. {inj} injured. Please send {s1}."),
    ],
    "cyclone": [
        ("Cyclone makes landfall near {place}: {dead} killed, {inj} injured",
         "Power is out across {state}. {resc} stranded in coastal villages. Shortage of {s1} and {s2} reported."),
    ],
    "collapse": [
        ("Building collapses in {place}; {resc} trapped, {dead} dead",
         "{inj} injured, rushed to hospital. NDRF and fire services on site, ambulances and cranes needed."),
    ],
}

NEWS_OUTLETS = ["Demo Herald", "Sample Times of India", "Mockstream News", "Test Gazette"]
OFFICIAL = ["Demo State Disaster Authority"]
SOCIAL_USERS = ["demo_user_17", "sample_reporter", "test_citizen_42", "mock_volunteer"]
ROAD_LINES = ["Roads to several areas are blocked.", "The main highway is cut off by debris.",
              "Roads are partially blocked in places.", "", ""]
WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split()


def _num(rng, n):
    """Write a number as digits, a word, or with thousands separators, like real headlines do."""
    if n <= 15 and rng.random() < 0.35:
        return WORDS[n]
    return f"{n:,}"


def _counts(rng, kind):
    big = kind in ("flood", "cyclone")
    return {"dead": rng.randint(2, 60), "inj": rng.randint(5, 150),
            "resc": rng.randint(10, 400 if big else 80)}


def _item(rng, now, kind, place, state, source_type, source_name):
    c = {k: _num(rng, v) for k, v in _counts(rng, kind).items()}
    s1, s2 = rng.sample(SUPPLIES, 2)
    head_t, body_t = rng.choice(TEMPLATES[kind])
    fill = dict(place=place, state=state, mag=round(rng.uniform(5.0, 7.2), 1), s1=s1, s2=s2, **c)
    headline, body = head_t.format(**fill), body_t.format(**fill) + " " + rng.choice(ROAD_LINES)
    post = {"source_name": source_name, "source_type": source_type,
            "timestamp": now - timedelta(seconds=rng.randint(10, 540)), "link": None,
            "has_link": source_type != "social"}
    if source_type == "social":
        flavor = rng.random()
        if flavor < 0.25:   # sensational / rumor style
            post["text"] = f"OMG HUGE {kind.upper()} IN {place.upper()}!!! {c['dead']} DEAD RT IF YOU CARE"
        elif flavor < 0.45:
            post["text"] = f"Unconfirmed rumor: {kind} in {place}, {c['dead']} dead, old video going around"
        else:
            post["text"] = f"{kind.capitalize()} in {place}, {c['resc']} people trapped, need {s1} urgently. Pic from our street"
            post["has_media"] = True
        post["author"] = {"verified": False, "followers": rng.choice([8, 40, 350, 2500]),
                          "following": rng.choice([60, 300, 900]), "account_age_days": rng.choice([5, 90, 700, 2000])}
    else:
        post["text"] = f"{headline}. {body}".strip()
    return post


def generate(count=None, seed=None):
    rng = random.Random(seed)
    now = datetime.now(timezone.utc)
    n = count or rng.randint(3, 5)
    posts, used = [], []
    for _ in range(n):
        if used and rng.random() < 0.35:            # another outlet reports the same event
            kind, place, state = rng.choice(used)
        else:
            kind = rng.choice(list(TEMPLATES))
            place, state = rng.choice(PLACES)
            used.append((kind, place, state))
        stype = rng.choices(["news", "official", "social"], weights=[5, 1, 4])[0]
        name = {"news": rng.choice(NEWS_OUTLETS), "official": OFFICIAL[0],
                "social": "demo:" + rng.choice(SOCIAL_USERS)}[stype]
        posts.append(_item(rng, now, kind, place, state, stype, name))
    return posts


if __name__ == "__main__":
    for p in generate():
        print(f"[{p['source_type']}] {p['source_name']}: {p['text']}\n")
