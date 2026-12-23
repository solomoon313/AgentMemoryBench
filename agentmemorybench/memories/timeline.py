"""Historical conversation clock shared by memory adapters."""

from datetime import datetime, timezone


def timeline(conversation, events):
    """Use the visible session clock, with 1 ms per turn and 1 s per later event."""
    sessions = {s["session_index"]: s for s in conversation["sessions"]}
    clock = []
    for i, event in enumerate(events):
        if "source_session" in event:
            stamp = sessions[event["source_session"]]["date_time"]
            date = datetime.strptime(stamp, "%I:%M %p on %d %B, %Y").replace(tzinfo=timezone.utc)
            clock.append((int(date.timestamp() * 1000) + event["source_offset"] * 1000, []))
        elif event["kind"] == "session":
            raw = sessions[event["session"]]
            stamp = raw["date_time"]
            text = "\n".join([stamp, *(f"{m['speaker']}: {m['text']}" for m in raw["messages"])])
            if text != event["text"]:
                raise ValueError("LoCoMo dialogue differs from the frozen plan")
            date = datetime.strptime(stamp, "%I:%M %p on %d %B, %Y").replace(tzinfo=timezone.utc)
            base = int(date.timestamp() * 1000)
            if clock and base <= clock[-1][0] + len(clock[-1][1]):
                raise ValueError("Overlapping LoCoMo session clocks")
            anchor = i
            turns = [
                dict(
                    sender_id=m["speaker"].lower(),
                    sender_name=m["speaker"],
                    role="user",
                    timestamp=base + j,
                    content=m["text"],
                )
                for j, m in enumerate(raw["messages"])
            ]
            clock.append((base, turns))
        else:
            clock.append((base + (i - anchor) * 1000, []))
    return clock
