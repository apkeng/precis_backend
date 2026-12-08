"""One-off retag for the 2026-12 topic split:

    natintl (National & International Events) -> natevents and/or intlevents
    envsec  (Environment & Security)          -> env and/or security

Claude reads each affected event (title, dek, opening of its first clipping)
plus the stems of its pooled quiz questions tagged with an old topic, and
picks the new topic(s). Answers are cached in data/topic_split.json so a rerun
only asks about events not yet classified.

    python scripts/split_topics.py            # classify, write the cache, print a summary
    python scripts/split_topics.py --write    # also rewrite events.topics and quiz pools

Run from the repo root with .env loaded. Stop the server before --write and
back up data/precis.db first.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm, store  # noqa: E402
from app.topics import TOPICS_BY_ID  # noqa: E402

SPLITS = {"natintl": ["natevents", "intlevents"], "envsec": ["env", "security"]}
CACHE = Path("data/topic_split.json")
BATCH = 15
WORKERS = 4

SYSTEM = f"""You retag news events for a UPSC civil-services current-affairs app. \
Two old syllabus topics are being split in two:

- natintl (National & International Events) becomes
  natevents - {TOPICS_BY_ID['natevents'].scope}
  intlevents - {TOPICS_BY_ID['intlevents'].scope}
- envsec (Environment & Security) becomes
  env - {TOPICS_BY_ID['env'].scope}
  security - {TOPICS_BY_ID['security'].scope}

For each event, for each old topic it carries, choose the replacement(s): \
usually one, both only when the event genuinely covers both sides (e.g. an \
Indian event with a substantial foreign dimension, or a story that is both \
environmental and a security matter). If an envsec event fits neither side \
well, pick the closer one. Then give each listed quiz question exactly one \
replacement topic, chosen from that event's replacements for the question's \
old topic."""


def _schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "events": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "natintl": {"type": "array", "items": {"type": "string", "enum": SPLITS["natintl"]}},
                        "envsec": {"type": "array", "items": {"type": "string", "enum": SPLITS["envsec"]}},
                        "questions": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "topic": {"type": "string", "enum": [t for v in SPLITS.values() for t in v]},
                                },
                                "required": ["id", "topic"],
                            },
                        },
                    },
                    "required": ["id", "natintl", "envsec", "questions"],
                },
            }
        },
        "required": ["events"],
    }


def _affected(conn: sqlite3.Connection) -> list[dict]:
    out = []
    for row in conn.execute("SELECT id, title, dek, topics, quiz FROM events ORDER BY date"):
        old = [t for t in json.loads(row["topics"]) if t in SPLITS]
        pool = json.loads(row["quiz"]) if row["quiz"] else []
        qs = [q for q in pool if q.get("topic") in SPLITS]
        if not old and not qs:
            continue
        clip = conn.execute(
            "SELECT text FROM clippings WHERE event_id=? ORDER BY created_at LIMIT 1", (row["id"],)
        ).fetchone()
        out.append({
            "id": row["id"], "title": row["title"], "dek": row["dek"],
            "old": sorted(set(old) | {q["topic"] for q in qs}),
            "lead": (clip["text"] if clip else "")[:600],
            "questions": [{"id": q["id"], "old": q["topic"], "stem": q["stem"][:300]} for q in qs],
        })
    return out


def _valid(ev: dict, ans: dict) -> bool:
    for old in ev["old"]:
        if not ans.get(old):
            return False
    got = {q["id"]: q["topic"] for q in ans.get("questions", [])}
    for q in ev["questions"]:
        if got.get(q["id"]) not in ans.get(q["old"], []):
            return False
    return True


def _classify(batch: list[dict]) -> dict[str, dict]:
    lines = []
    for ev in batch:
        lines.append(f"EVENT {ev['id']}\nOld topics: {', '.join(ev['old'])}\nTitle: {ev['title']}\n"
                     f"Dek: {ev['dek']}\nOpening: {ev['lead']}")
        for q in ev["questions"]:
            lines.append(f"  QUESTION {q['id']} (old topic {q['old']}): {q['stem']}")
        lines.append("")
    prompt = ("Retag these events. Return every event id; leave a list empty for an old "
              "topic the event does not carry.\n\n" + "\n".join(lines))
    result = llm.generate_json(SYSTEM, prompt, _schema(), effort="low")
    by_id = {e["id"]: e for e in result["events"]}
    return {ev["id"]: by_id[ev["id"]] for ev in batch if ev["id"] in by_id and _valid(ev, by_id[ev["id"]])}


def main() -> None:
    cache: dict[str, dict] = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    with store._conn() as conn:
        affected = _affected(conn)
    todo = [ev for ev in affected if ev["id"] not in cache or not _valid(ev, cache[ev["id"]])]
    print(f"{len(affected)} affected events; {len(todo)} to classify.")

    for attempt in range(3):
        if not todo:
            break
        batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
        with ThreadPoolExecutor(WORKERS) as pool:
            for got in pool.map(_classify, batches):
                cache.update(got)
        CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        todo = [ev for ev in todo if ev["id"] not in cache]
        print(f"pass {attempt + 1}: {len(todo)} still unclassified")
    if todo:
        sys.exit(f"Could not classify: {[ev['id'] for ev in todo]}")

    tally = Counter()
    for ev in affected:
        for old in ev["old"]:
            tally[f"{old} -> {'+'.join(cache[ev['id']][old])}"] += 1
    for k, n in sorted(tally.items()):
        print(f"  {k}: {n}")

    if "--write" not in sys.argv:
        print("Dry run - pass --write to apply.")
        return

    with store._conn() as conn:
        for ev in affected:
            ans = cache[ev["id"]]
            row = conn.execute("SELECT topics, quiz FROM events WHERE id=?", (ev["id"],)).fetchone()
            topics: list[str] = []
            for t in json.loads(row["topics"]):
                topics.extend(ans[t] if t in SPLITS else [t])
            topics = list(dict.fromkeys(topics))
            quiz = row["quiz"]
            if quiz:
                qmap = {q["id"]: q["topic"] for q in ans["questions"]}
                pool = json.loads(quiz)
                for q in pool:
                    if q.get("topic") in SPLITS:
                        q["topic"] = qmap[q["id"]]
                quiz = json.dumps(pool)
            conn.execute("UPDATE events SET topics=?, quiz=? WHERE id=?", (json.dumps(topics), quiz, ev["id"]))
        left = conn.execute(
            "SELECT count(*) FROM events WHERE topics LIKE '%natintl%' OR topics LIKE '%envsec%' "
            "OR quiz LIKE '%\"natintl\"%' OR quiz LIKE '%\"envsec\"%'"
        ).fetchone()[0]
    print(f"Applied to {len(affected)} events; {left} rows still mention an old topic.")


if __name__ == "__main__":
    main()
