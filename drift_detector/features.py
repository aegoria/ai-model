"""
features.py
-----------
what the drift model knows about an event: one table of numbers per detector, with a row for every
event in the order of time. what the account did lately, what was started, who went where, and when.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

HOUR, FIVE_MINUTES = (int(pd.Timedelta(w).value) for w in ("1h", "5min"))   # in nanoseconds, like the times

FAILED = 4625
PROCESS = {4688, 4689}
PRIVILEGE = {4672, 4673}
PRIVILEGED_LOGON = {4648, 4672}

SUSPICIOUS = re.compile(
    r"powershell|-enc|-nop|bypass|invoke-|iex\b|downloadstring|webclient|certutil|bitsadmin|wmic|mshta|"
    r"rundll32|regsvr32|schtasks|sc\.exe|net\s+user|net\s+group|mimikatz|procdump|lsass",
    re.IGNORECASE,
)
ENCODED = re.compile(r"-enc\b|/enc\b|base64", re.IGNORECASE)
OFFICE = {"winword.exe", "excel.exe", "powerpnt.exe", "outlook.exe", "onenote.exe"}


def in_order(events: pd.DataFrame) -> pd.DataFrame:
    """
    sorted by time, with real dates and numbers, and without events nobody knows the time of. every table
    here comes out in this order, so whatever is put next to one has to go through this first.
    """
    events = events.assign(
        timestamp=pd.to_datetime(events["timestamp"], utc=True, errors="coerce"),
        event_id=pd.to_numeric(events["event_id"], errors="coerce").fillna(0).astype(int),
    )
    timed = events.dropna(subset="timestamp")
    if len(timed) < len(events):
        print(f"  {len(events) - len(timed)} events without a readable time left out")
    return timed.sort_values("timestamp", kind="stable").reset_index(drop=True)


def _column(events: pd.DataFrame, name: str, missing: str = "") -> pd.Series:
    return events[name].fillna(missing) if name in events else pd.Series(missing, index=events.index)


def _nanoseconds(events: pd.DataFrame) -> np.ndarray:
    return events["timestamp"].to_numpy("datetime64[ns]").astype("int64")


def _groups(names: np.ndarray):
    """the positions of every group, each in order of time."""
    order = np.argsort(names, kind="stable")
    ordered = names[order]
    return np.split(order, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1) if len(names) else []


def _distinct(times: np.ndarray, names, values, window: int) -> np.ndarray:
    """how many different values the group of an event had within the window that ends with it."""
    codes, result = pd.factorize(pd.Series(values), use_na_sentinel=False)[0], np.zeros(len(times))
    for rows in _groups(pd.factorize(pd.Series(names))[0]):
        seen: dict[int, int] = {}
        start = 0
        for row in rows:
            seen[codes[row]] = seen.get(codes[row], 0) + 1
            while times[rows[start]] < times[row] - window:
                left = codes[rows[start]]
                seen[left] -= 1
                if not seen[left]:
                    del seen[left]
                start += 1
            result[row] = len(seen)
    return result


def _count(times: np.ndarray, names, flags: np.ndarray, window: int) -> np.ndarray:
    """how many flagged events the group of an event had within the window that ends with it."""
    result = np.zeros(len(times))
    for rows in _groups(pd.factorize(pd.Series(names))[0]):
        until = np.cumsum(flags[rows])
        start = np.searchsorted(times[rows], times[rows] - window)
        result[rows] = until - np.concatenate([[0], until])[start]
    return result


def _distinct_so_far(names, values) -> np.ndarray:
    first = ~pd.DataFrame({"name": np.asarray(names), "value": np.asarray(values)}).duplicated()
    return first.groupby(np.asarray(names)).cumsum().to_numpy(float)


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    _, counts = np.unique(np.frombuffer(text.encode("utf-8", errors="replace"), dtype=np.uint8), return_counts=True)
    p = counts / counts.sum()
    return float(-np.dot(p, np.log2(p + 1e-12)))


def user_features(events: pd.DataFrame) -> pd.DataFrame:
    """what the account did in the last hour."""
    user = _column(events, "user", "UNKNOWN")
    if "SubjectUserName" in events:
        user = events["SubjectUserName"].fillna(user)
    user, times, number = user.astype(str), _nanoseconds(events), events["event_id"]
    return pd.DataFrame({
        "user_logon_rate_1h": _distinct(times, user, times, HOUR),
        "user_failed_logon_1h": _count(times, user, (number == FAILED).to_numpy(), HOUR),
        "user_unique_hosts_1h": _distinct(times, user, _column(events, "computer", "UNKNOWN").astype(str), HOUR),
        "user_priv_use_1h": _count(times, user, number.isin(PRIVILEGE).to_numpy(), HOUR),
        "user_process_diversity": _distinct_so_far(user, _column(events, "NewProcessName")),
        "user_encoded": pd.factorize(user, sort=True)[0],
    }, index=events.index)


def process_features(events: pd.DataFrame) -> pd.DataFrame:
    """what was started, and how."""
    command, program, parent = (_column(events, c).astype(str) for c in ("CommandLine", "NewProcessName", "ParentProcessName"))
    return pd.DataFrame({
        "cmdline_length": command.str.len(),
        "cmdline_entropy": command.map(_entropy).astype(float),
        "suspicious_token_count": command.map(lambda c: len(SUSPICIOUS.findall(c))),
        "has_encoded_payload": command.map(lambda c: int(bool(ENCODED.search(c)))),
        "process_depth": command.str.count(r"\\"),
        "is_process_event": events["event_id"].isin(PROCESS).astype(int),
        "parent_is_office": parent.str.lower().str.split("\\").str[-1].isin(OFFICE).astype(int),
        "proc_name_encoded": pd.factorize(program, sort=True)[0],
    }, index=events.index)


def graph_features(events: pd.DataFrame) -> pd.DataFrame:
    """who went where: an account signs in to another one on a host."""
    source = _column(events, "SubjectUserName").astype(str)
    target = _column(events, "TargetUserName").astype(str) + "@" + _column(events, "computer").astype(str)
    way, times = source + "\u2192" + target, _nanoseconds(events)
    return pd.DataFrame({
        "src_out_degree_1h": _distinct(times, source, target, HOUR),
        "dst_in_degree_1h": _distinct(times, target, source, HOUR),
        "edge_frequency_1h": _distinct(times, way, times, HOUR),
        "is_new_edge": (~way.duplicated()).astype(int),
        "is_privileged_logon": events["event_id"].isin(PRIVILEGED_LOGON).astype(int),
        "hop_count": np.ones(len(events)),      # meant to count the hosts on the way here, but always was 1
    }, index=events.index)


def temporal_features(events: pd.DataFrame) -> pd.DataFrame:
    """when, and how busy it was."""
    at, user, times = events["timestamp"], _column(events, "SubjectUserName", "UNKNOWN").astype(str), _nanoseconds(events)
    hour, day = at.dt.hour, at.dt.day_of_week
    # everybody's events are counted in fixed steps of five minutes, those of the account up to the event
    step = at.dt.floor("5min")
    return pd.DataFrame({
        "hour_of_day": hour,
        "day_of_week": day,
        "is_off_hours": ((hour < 7) | (hour >= 19)).astype(int),
        "is_weekend": (day >= 5).astype(int),
        "seconds_since_prev": at.groupby(user).diff().dt.total_seconds().clip(upper=3600).fillna(3600),
        "events_last_5min": step.groupby(step).transform("size"),
        "user_events_last_5min": _distinct(times, user, np.arange(len(events)), FIVE_MINUTES),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
    }, index=events.index)


def build_all_features(events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    events = in_order(events)
    return {
        "user": user_features(events),
        "process": process_features(events),
        "graph": graph_features(events),
        "temporal": temporal_features(events),
    }
