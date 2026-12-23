"""Permanent hourly archive: one row per UTC hour, kept next to the 5-min ring.

Rows are idempotent per ``ts``: a re-delivered hour replaces the stored one unless the
stored row is backed by more valid minutes.

Serialisation (``to_dict`` / ``from_dict``) is columnar and compact:

- ``version``: format version (1);
- ``ts``: first timestamp followed by successive differences (seconds);
- temperatures (``t_start t_end t_mean out_sensor out_weather nb_mean setpoint``): °C ×100
  as integers;
- ``u_mean q_mean sun``: ×1000 as integers;
- ``valid_min``, ``flags``: plain integers;
- ``q_lag``: the emitter lag ``(τ_h, d)`` in minutes each row's ``q_mean`` was built with,
  run-length encoded as ``[[rows, tau, d], …]`` in row order (``tau``/``d`` ``null`` =
  unknown); optional on load (stores written before it existed read as unknown lag);
- every column except ``ts`` / ``flags`` is delta-encoded against the previous non-null
  value (keeps two years of hours well under 1 MB); ``null`` = missing.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

import numpy as np

from .types import HourRow

FORMAT_VERSION = 1
_SCALE_TEMP = 100
_SCALE_FRAC = 1000
_TEMP_COLS = ("t_start", "t_end", "t_mean", "out_sensor", "out_weather", "nb_mean", "setpoint")
_FRAC_COLS = ("u_mean", "q_mean", "sun")
_FLOAT_COLS = _TEMP_COLS + _FRAC_COLS
_INT_COLS = ("valid_min", "flags")
_LAG_COLS = ("q_tau_min", "q_d_min")  # optional, plain numbers


def _scale(col: str) -> int:
    return _SCALE_TEMP if col in _TEMP_COLS else _SCALE_FRAC


def _is_missing(v: float | None) -> bool:
    return v is None or v != v


class HourlyArchive:
    """Sorted, de-duplicated collection of :class:`HourRow`."""

    def __init__(self) -> None:
        self._rows: dict[int, HourRow] = {}
        self._cols: dict[str, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self._rows)

    def append(self, row: HourRow) -> None:
        old = self._rows.get(row.ts)
        if old is None or row.valid_min >= old.valid_min:
            self._rows[row.ts] = row
            self._cols = None

    def extend(self, rows: Iterable[HourRow]) -> None:
        for r in rows:
            self.append(r)

    def rows(self) -> list[HourRow]:
        return [self._rows[k] for k in sorted(self._rows)]

    def columns(self) -> dict[str, np.ndarray]:
        """Column arrays sorted by ``ts``.

        Cached until the next ``append`` / ``extend`` / ``trim``. The arrays are the cached
        ones, flagged read-only (``writeable = False``); the dict itself is a fresh copy.
        Take ``.copy()`` of an array if you need to modify it.
        """
        if self._cols is None:
            self._cols = self._build_columns()
        return dict(self._cols)

    def _build_columns(self) -> dict[str, np.ndarray]:
        rows = self.rows()
        out: dict[str, np.ndarray] = {"ts": np.array([r.ts for r in rows], dtype=np.int64)}
        for c in _FLOAT_COLS:
            out[c] = np.array(
                [np.nan if _is_missing(v := getattr(r, c)) else v for r in rows], dtype=float
            )
        for c in _INT_COLS:
            out[c] = np.array([getattr(r, c) for r in rows], dtype=np.int64)
        for c in _LAG_COLS:
            out[c] = np.array(
                [np.nan if (v := getattr(r, c)) is None else v for r in rows], dtype=float
            )
        for arr in out.values():
            arr.flags.writeable = False
        return out

    def trim(self, max_days: int) -> None:
        """Drop rows older than ``max_days`` relative to the newest row."""
        if not self._rows:
            return
        cutoff = max(self._rows) - max_days * 86400
        self._rows = {k: v for k, v in self._rows.items() if k >= cutoff}
        self._cols = None

    def coverage_by_month(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for ts in sorted(self._rows):
            key = datetime.fromtimestamp(ts, UTC).strftime("%Y-%m")
            out[key] = out.get(key, 0) + 1
        return out

    # ----- serialisation -----
    def to_dict(self) -> dict[str, Any]:
        rows = self.rows()
        d: dict[str, Any] = {"version": FORMAT_VERSION, "n": len(rows)}
        ts = [r.ts for r in rows]
        d["ts"] = [ts[0], *(b - a for a, b in zip(ts, ts[1:], strict=False))] if ts else []
        for c in _FLOAT_COLS:
            k = _scale(c)
            vals: list[int | None] = []
            prev = 0
            for r in rows:
                v = getattr(r, c)
                if _is_missing(v):
                    vals.append(None)
                else:
                    q = round(v * k)
                    vals.append(q - prev)
                    prev = q
            d[c] = vals
        for c in _INT_COLS:
            d[c] = [getattr(r, c) for r in rows]
        runs: list[list[Any]] = []
        for r in rows:
            lag = [r.q_tau_min, r.q_d_min]
            if runs and runs[-1][1:] == lag:
                runs[-1][0] += 1
            else:
                runs.append([1, *lag])
        d["q_lag"] = runs
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> HourlyArchive:
        if d.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported hourly archive version: {d.get('version')!r}")
        if "ts" not in d:
            raise ValueError("hourly archive: missing column 'ts'")
        n = len(d["ts"])
        for c in (*_FLOAT_COLS, *_INT_COLS):
            if c not in d:
                raise ValueError(f"hourly archive: missing column {c!r}")
            if len(d[c]) != n:
                raise ValueError(f"hourly archive: column {c!r} has {len(d[c])} values, not {n}")
        a = cls()
        ts: list[int] = []
        acc = 0
        for i, x in enumerate(d["ts"]):
            if not isinstance(x, int) or isinstance(x, bool):
                raise ValueError(f"hourly archive: ts value {x!r} is not an integer")
            acc = x if i == 0 else acc + x
            ts.append(acc)
        cols: dict[str, list[float | None]] = {}
        for c in _FLOAT_COLS:
            k = _scale(c)
            vals: list[float | None] = []
            prev = 0
            for x in d[c]:
                if x is None:
                    vals.append(None)
                else:
                    prev += x
                    vals.append(prev / k)
            cols[c] = vals
        lag_cols: dict[str, list[float | None]] = {c: [] for c in _LAG_COLS}
        for run in d.get("q_lag") or [[n, None, None]]:
            count, tau, dly = int(run[0]), run[1], run[2]
            lag_cols["q_tau_min"] += [None if tau is None else float(tau)] * count
            lag_cols["q_d_min"] += [None if dly is None else float(dly)] * count
        if len(lag_cols["q_tau_min"]) != n:
            raise ValueError(
                f"hourly archive: column 'q_lag' covers {len(lag_cols['q_tau_min'])} rows, not {n}"
            )
        for i in range(n):
            # direct fill: columns validated above, ts unique by dict key; rows() sorts on read
            a._rows[ts[i]] = HourRow(
                ts=ts[i],
                valid_min=int(d["valid_min"][i]),
                flags=int(d["flags"][i]),
                **{c: cols[c][i] for c in _FLOAT_COLS},
                **{c: lag_cols[c][i] for c in _LAG_COLS},
            )
        return a
