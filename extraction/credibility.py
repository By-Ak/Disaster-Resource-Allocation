import hashlib
import math
import re
from datetime import datetime, timedelta, timezone

SOURCE_TRUST = {"official": 0.95, "news": 0.80, "social_verified": 0.55,
                "social": 0.30, "unknown": 0.20}

WEIGHTS = {"source_trust": 0.30, "account": 0.15, "content": 0.15,
           "model": 0.10, "corroboration": 0.30}

HEDGE = re.compile(r"\b(rumou?rs?|unconfirmed|allegedly|fake|hoax|old (?:video|footage|photo|pic)|"
                   r"throwback|drill|simulation|movie|prank|satire|unverified|clickbait|"
                   r"not sure if)\b", re.I)
HYPE = re.compile(r"(\brt if\b|share this|retweet|must see|go viral|!!!)", re.I)


def _norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def _hash(text):
    return hashlib.md5(_norm(text).encode()).hexdigest()


def _now():
    return datetime.now(timezone.utc)


class CredibilityScorer:
    def __init__(self, window_hours=6):
        self.window = timedelta(hours=window_hours)
        self.reports = []   # recent disaster-related reports used for corroboration

    # ---------- factors ----------
    @staticmethod
    def _account(author):
        if not author:
            return 0.3
        if "engagement" in author:   # Reddit: no follower data, so use upvotes + comments
            eng = min(math.log10((author["engagement"] or 0) + 1) / 3, 1.0)
            return 0.30 * float(bool(author.get("verified"))) + 0.30 * min(
                (author.get("account_age_days") or 0) / 730, 1.0) + 0.40 * eng
        verified = 1.0 if author.get("verified") else 0.0
        age = min((author.get("account_age_days") or 0) / 730, 1.0)
        followers = min(math.log10((author.get("followers") or 0) + 1) / 5, 1.0)
        following = author.get("following") or 0
        ratio = min(((author.get("followers") or 0) / max(following, 1)) / 2, 1.0)
        score = 0.30 * verified + 0.30 * age + 0.25 * followers + 0.15 * ratio
        return score * 0.3 if author.get("bot") else score   # accounts flagged as bots

    @staticmethod
    def _content(post, analysis, flags):
        text = post["text"]
        s = 0.5
        if analysis.get("locations"):
            s += 0.2
        if any(analysis.get(k) is not None for k in ("dead", "injured", "need_rescue", "missing")):
            s += 0.2
        if post.get("has_media") or post.get("has_link"):
            s += 0.1
        if HEDGE.search(text):
            s -= 0.4
            flags.append("hedging/rumor/old-content language")
        if HYPE.search(text):
            s -= 0.2
            flags.append("engagement-bait wording")
        letters = [c for c in text if c.isalpha()]
        if letters and sum(c.isupper() for c in letters) / len(letters) > 0.5 and len(letters) > 15:
            s -= 0.2
            flags.append("mostly capital letters")
        if len(text) < 30:
            s -= 0.1
        return max(0.0, min(1.0, s))

    def _corroboration(self, post, analysis, now):
        locs = {l.lower() for l in analysis.get("locations", [])}
        me = post.get("source_name", "unknown")
        if not locs:
            return 0.1, 0
        groups = {}
        for r in self.reports:
            if now - r["ts"] > self.window or r["source"] == me or not (locs & r["locs"]):
                continue
            groups[r["hash"]] = max(groups.get(r["hash"], 0), r["trust"])  # identical text = 1 voice
        n = len(groups)
        score = {0: 0.1, 1: 0.5, 2: 0.75}.get(n, 1.0)
        if n and max(groups.values()) >= 0.8:
            score = max(score, 0.9)
        return score, n

    # ---------- main ----------
    def score(self, post, analysis):
        now = post.get("timestamp") or _now()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        stype = post.get("source_type", "unknown")
        trust = SOURCE_TRUST.get(stype, 0.2)
        is_social = stype in ("social", "social_verified")
        flags = []

        factors = {
            "source_trust": trust,
            "account": self._account(post.get("author")) if is_social else None,
            "content": self._content(post, analysis, flags),
            "model": analysis.get("scores", {}).get("related"),
            "corroboration": None,
        }
        corr, n_other = self._corroboration(post, analysis, now)
        factors["corroboration"] = corr

        used = {k: v for k, v in factors.items() if v is not None}
        total_w = sum(WEIGHTS[k] for k in used)
        score = sum(WEIGHTS[k] * v for k, v in used.items()) / total_w

        h = _hash(post["text"])
        dupes = {r["source"] for r in self.reports
                 if r["hash"] == h and r["source"] != post.get("source_name") and now - r["ts"] <= self.window}
        if len(dupes) >= 2:
            score *= 0.7
            flags.append(f"identical text from {len(dupes) + 1} accounts (copy-paste/bot?)")

        if is_social and stype == "social" and n_other == 0:
            score = min(score, 0.6)
            flags.append("uncorroborated post from unverified account")
        if n_other == 0:
            flags.append("no independent corroboration yet")
        else:
            flags.append(f"{n_other} independent source(s) report the same place")

        if analysis.get("is_disaster"):
            self.reports.append({"ts": now, "source": post.get("source_name", "unknown"),
                                 "locs": {l.lower() for l in analysis.get("locations", [])},
                                 "hash": h, "trust": trust})
            self.reports = [r for r in self.reports if now - r["ts"] <= self.window]

        level = "high" if score >= 0.70 else "medium" if score >= 0.45 else "low"
        return {"credibility": round(score, 3), "level": level,
                "factors": {k: (None if v is None else round(v, 3)) for k, v in factors.items()},
                "flags": flags}
