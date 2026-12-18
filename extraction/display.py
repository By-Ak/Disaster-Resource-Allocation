from datetime import datetime, timezone

COUNT_FIELDS = [("dead", "Dead"), ("injured", "Injured"), ("need_rescue", "Need rescue"), ("missing", "Missing")]
def _nice(s):
    return s.replace("_", " ")


LEVEL_ORDER = {"high": 2, "medium": 1, "low": 0}


def _place(rec):
    locs = rec.get("locations") or []
    return ", ".join(locs[:3]) if locs else "Unknown location"


def slim(rec):
    """Only fields that carry information. Raw model scores and factor breakdowns are dropped;
    warning flags are kept only when the report is not rated high."""
    c = rec["credibility"]
    out = {
        "location": rec.get("locations") or None,
        "disaster_types": rec.get("disaster_types") or None,
        **{k: rec.get(k) for k, _ in COUNT_FIELDS},
        "road_status": rec.get("road_status"),
        "supplies_needed": rec.get("supplies_needed") or None,
        "credibility": c["credibility"],
        "level": c["level"],
        "warnings": c["flags"] if c["level"] != "high" else None,
        "source": rec.get("source"),
        "published": rec.get("published"),
        "link": rec.get("link"),
    }
    return {k: v for k, v in out.items() if v not in (None, [], "")}


def format_console(rec):
    c = rec["credibility"]
    types = "/".join(_nice(t) for t in rec.get("disaster_types", [])) or "disaster"
    lines = [f"[{c['level'].upper()} {c['credibility']:.2f}] {_place(rec)} - {types}"]
    counts = [f"{label} {rec[k]:,}" for k, label in COUNT_FIELDS if rec.get(k) is not None]
    if counts:
        lines.append("  " + " | ".join(counts))
    if rec.get("road_status"):
        lines.append("  Roads: " + rec["road_status"])
    if rec.get("supplies_needed"):
        lines.append("  Needs: " + ", ".join(_nice(s) for s in rec["supplies_needed"]))
    when = (rec.get("published") or "")[11:16]
    lines.append(f"  {rec.get('source', '?')}" + (f" - {when} UTC" if when else "")
                 + (f" - {rec['link']}" if rec.get("link") else ""))
    if c["level"] != "high":
        lines.append("  Check: " + "; ".join(c["flags"]))
    return "\n".join(lines)


def aggregate(records):
    """Merge reports about the same place into one event. Counts use the maximum reported."""
    groups = {}
    for r in records:
        key = (r["locations"][0].lower() if r.get("locations") else "unknown")
        groups.setdefault(key, []).append(r)
    events = []
    for rs in groups.values():
        best = max(rs, key=lambda r: r["credibility"]["credibility"])
        # figures come only from medium/high reports, so one dubious post can't inflate the numbers
        # (if every report is low, use them all and the event itself is rated low)
        trusted = [r for r in rs if r["credibility"]["level"] != "low"] or rs
        ev = {
            "location": _place(best),
            "disaster_types": sorted({t for r in rs for t in r.get("disaster_types", [])}) or None,
        }
        for k, _ in COUNT_FIELDS:
            vals = [r[k] for r in trusted if r.get(k) is not None]
            ev[k] = max(vals) if vals else None
        statuses = {r.get("road_status") for r in trusted}
        ev["road_status"] = "blocked" if "blocked" in statuses else "partly" if "partly" in statuses else None
        ev.update({
            "supplies_needed": sorted({s for r in trusted for s in r.get("supplies_needed", [])}) or None,
            "confidence": best["credibility"]["credibility"],
            "level": best["credibility"]["level"],
            "reports": len(rs),
            "low_confidence_reports_ignored": (len(rs) - len(trusted)) or None,
            "independent_sources": len({r.get("source") for r in rs}),
            "last_updated": max(r.get("published") or "" for r in rs) or None,
            "links": [r["link"] for r in sorted(rs, key=lambda r: -r["credibility"]["credibility"])
                      if r.get("link")][:3] or None,
        })
        events.append({k: v for k, v in ev.items() if v is not None})
    events.sort(key=lambda e: (-LEVEL_ORDER[e["level"]], -e["confidence"]))
    return events
