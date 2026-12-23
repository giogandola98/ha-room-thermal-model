"""Heat-signal adapters: one ``u`` in [0, 1] (or unknown) per zone configuration.

The model needs a single number, the share of full heat output reaching the zone. Each
adapter turns the states of one configuration into a :class:`HeatSignal`; everything
downstream is identical. All adapters share the same boiler gate: when a shared heat
source (on/off entity or numeric sensor) is configured, ``off`` forces 0 and an unknown
source makes the signal unknown (unless the signal is already 0).

Versatile Thermostat keeps its percentages in nested, version-dependent attributes; they
are read defensively (any non-dict on the way gives ``None``) and fall back to
``hvac_action``.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from homeassistant.core import State

from .inputs import (
    ZoneInputs,
    effort_from_climate,
    effort_from_sensor,
    heat_source_on,
    is_valid_state,
    to_float,
)

States = dict[str, State | None]

POWER_HISTORY = 2000  # samples kept to normalise a power sensor
POWER_QUANTILE = 0.95
MIN_POWER_SAMPLES = 5

# (path, divisor): VTherm percentages are 0..100, ``on_percent`` is already a 0..1 ratio.
VTHERM_PATHS: tuple[tuple[tuple[str, ...], float], ...] = (
    (("vtherm_over_climate_valve", "valve_regulation", "power_percent"), 100.0),
    (("vtherm_over_valve", "valve_open_percent"), 100.0),
    (("vtherm_over_switch", "on_percent"), 1.0),
    (("on_percent",), 1.0),
    (("power_percent",), 100.0),
)
VTHERM_MARKERS = frozenset(path[0] for path, _ in VTHERM_PATHS)


@dataclass(frozen=True, slots=True)
class HeatSignal:
    """Heat delivered to the zone: ``u`` in [0, 1], None = unknown; ``source`` = adapter."""

    u: float | None
    source: str


def _dig(attrs: Any, *path: str) -> Any:
    """Follow ``path`` through nested dicts; None on any missing key or non-dict."""
    node = attrs
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


class Adapter:
    """Base class: ``read`` applies the heat-source gate to the adapter's raw signal."""

    name = "adapter"

    def __init__(self, inputs: ZoneInputs) -> None:
        self.inputs = inputs

    def _raw(self, states: States, system_unit: str, ts: datetime | None = None) -> float | None:
        raise NotImplementedError

    def read(self, states: States, system_unit: str, ts: datetime | None = None) -> HeatSignal:
        """Read the signal; ``ts`` identifies the sample (stateful adapters count it once)."""
        u = self._raw(states, system_unit, ts)
        return HeatSignal(self._gate(u, states), self.name)

    def _gate(self, u: float | None, states: States) -> float | None:
        if self.inputs.heat_source is None or u == 0.0:
            return u
        on = heat_source_on(states.get(self.inputs.heat_source))
        if on is None:
            return None
        return u if on else 0.0

    def _climate(self, states: States) -> State | None:
        return states.get(self.inputs.climate) if self.inputs.climate else None

    def state(self) -> dict[str, Any]:
        """What the adapter learnt, to persist (``name`` + adapter-specific keys)."""
        return {"name": self.name}

    def restore(self, data: Any) -> None:
        """Adopt a :meth:`state` of the same adapter (anything else is ignored)."""


class ClimateAction(Adapter):
    """Climate reporting ``hvac_action``: heating = 1, idle/off = 0."""

    name = "climate_action"

    def _raw(self, states: States, system_unit: str, ts: datetime | None = None) -> float | None:
        return effort_from_climate(self._climate(states), system_unit)


class ClimateFallback(Adapter):
    """Climate without ``hvac_action``: mode on and target > current + margin (in °C)."""

    name = "climate_fallback"

    def _raw(self, states: States, system_unit: str, ts: datetime | None = None) -> float | None:
        return effort_from_climate(self._climate(states), system_unit)


class SourceOnly(Adapter):
    """No climate: the heat source on = 1, off = 0."""

    name = "source_only"

    def _raw(self, states: States, system_unit: str, ts: datetime | None = None) -> float | None:
        on = heat_source_on(states.get(self.inputs.heat_source or ""))
        return None if on is None else float(on)

    def _gate(self, u: float | None, states: States) -> float | None:
        return u  # the source is the signal


class DemandPercent(Adapter):
    """A demand sensor in % (TRV / valve position); the climate when it is invalid."""

    name = "demand_percent"

    def _raw(self, states: States, system_unit: str, ts: datetime | None = None) -> float | None:
        value = effort_from_sensor(states.get(self.inputs.effort_sensor or ""))
        if value is not None:
            return value
        return effort_from_climate(self._climate(states), system_unit)


class VThermPower(Adapter):
    """Versatile Thermostat percentages, falling back to ``hvac_action``."""

    name = "vtherm_power"

    def _raw(self, states: States, system_unit: str, ts: datetime | None = None) -> float | None:
        state = self._climate(states)
        if not is_valid_state(state):
            return None
        assert state is not None
        for path, divisor in VTHERM_PATHS:
            value = to_float(_dig(state.attributes, *path))
            if value is not None:
                return _clamp(value / divisor)
        return effort_from_climate(state, system_unit)


class SourcePower(Adapter):
    """Climate demand × the source's power, normalised by its running 95th percentile."""

    name = "source_power"

    def __init__(self, inputs: ZoneInputs) -> None:
        super().__init__(inputs)
        self._history: list[float] = []  # sorted, bounded by POWER_HISTORY
        self._order: deque[float] = deque()
        self._last_ts: datetime | None = None

    def _record(self, power: float, ts: datetime | None) -> None:
        """Add one sample (once per timestamp when ``ts`` is given)."""
        if ts is not None:
            if ts == self._last_ts:
                return
            self._last_ts = ts
        insort(self._history, power)
        self._order.append(power)
        if len(self._order) > POWER_HISTORY:
            old = self._order.popleft()
            del self._history[bisect_left(self._history, old)]

    def state(self) -> dict[str, Any]:
        """The power samples in arrival order (the oldest first) and their sensor."""
        return {
            "name": self.name,
            "entity": self.inputs.heat_source_power,
            "power": [round(p, 3) for p in self._order],
        }

    def restore(self, data: Any) -> None:
        if (
            not isinstance(data, dict)
            or data.get("name") != self.name
            or data.get("entity") != self.inputs.heat_source_power
        ):
            return  # another adapter or another power sensor: its scale does not apply
        raw = data.get("power")
        if not isinstance(raw, list):
            return
        for value in raw[-POWER_HISTORY:]:
            power = to_float(value)
            if power is not None and power > 0:
                self._record(power, None)

    def _normalised(self, power: float) -> float | None:
        """power / running p95; None while the history is shorter than MIN_POWER_SAMPLES."""
        if len(self._history) < MIN_POWER_SAMPLES:
            return None
        index = min(len(self._history) - 1, int(POWER_QUANTILE * len(self._history)))
        ref = self._history[index]
        return _clamp(power / ref) if ref > 0 else 0.0

    def _raw(self, states: States, system_unit: str, ts: datetime | None = None) -> float | None:
        power = to_float(self._state_value(states))
        if power is None:
            return None
        if power <= 0:
            return 0.0
        self._record(power, ts)
        demand = effort_from_climate(self._climate(states), system_unit)
        if demand is None:
            return None
        if demand == 0.0:
            return 0.0  # idle but running: the sample still teaches the scale
        scale = self._normalised(power)
        return None if scale is None else demand * scale

    def _state_value(self, states: States) -> Any:
        state = states.get(self.inputs.heat_source_power or "")
        return state.state if is_valid_state(state) and state is not None else None


class Unheated(Adapter):
    """A room without its own heat source: always 0."""

    name = "unheated"

    def _raw(self, states: States, system_unit: str, ts: datetime | None = None) -> float | None:
        return 0.0

    def _gate(self, u: float | None, states: States) -> float | None:
        return u


def resolve_adapter(inputs: ZoneInputs, states: States) -> Adapter:
    """Pick the adapter for a zone configuration (states decide climate vs VTherm)."""
    if inputs.unheated:
        return Unheated(inputs)
    if not inputs.climate:
        return SourceOnly(inputs)
    if inputs.heat_source_power:
        return SourcePower(inputs)
    if inputs.effort_sensor:
        return DemandPercent(inputs)
    state = states.get(inputs.climate)
    attrs = state.attributes if state is not None else {}
    if VTHERM_MARKERS & attrs.keys():
        return VThermPower(inputs)
    if is_valid_state(state) and "hvac_action" not in attrs:
        return ClimateFallback(inputs)
    return ClimateAction(inputs)


# adapters whose choice does not depend on the climate's attributes
_STATIC_ADAPTERS = (Unheated, SourceOnly, SourcePower, DemandPercent)


class AdapterCache:
    """The zone's adapter, resolved once (ledger ruling for the Phase 5 wiring).

    Until the climate entity has a valid state the choice is provisional (it cannot tell a
    Versatile Thermostat from a plain one); at the first valid state it is resolved again
    and then kept. A :class:`ClimateFallback` (valid but without ``hvac_action``) stays
    provisional: it is resolved once more when the climate's attribute set grows (an
    integration that publishes its attributes after the state). An option change reloads
    the entry, so a new cache resolves afresh.
    The cached instance keeps what it learns (SourcePower's power history); ``state``
    restores it after a restart when the same adapter is chosen.
    """

    def __init__(self, inputs: ZoneInputs, state: Any = None) -> None:
        self.inputs = inputs
        self.adapter: Adapter | None = None
        self._final = False
        self._pending = state if isinstance(state, dict) else None
        self._fallback_keys: frozenset[str] | None = None  # attributes seen by the fallback
        self._vtherm_rechecked = False  # the one late-VTherm re-resolve was used

    def get(self, states: States) -> Adapter:
        """The adapter for these states (resolved while not final).

        A final climate adapter (``ClimateAction`` / ``ClimateFallback``) is re-resolved
        once more when Versatile Thermostat attributes appear later (VTherm restores its
        attributes after the state): then it is final for good."""
        climate = states.get(self.inputs.climate) if self.inputs.climate else None
        if self._final and self.adapter is not None:
            if (
                self._vtherm_rechecked
                or not isinstance(self.adapter, (ClimateAction, ClimateFallback))
                or climate is None
                or not VTHERM_MARKERS & climate.attributes.keys()
            ):
                return self.adapter
            self._vtherm_rechecked = True
            new = resolve_adapter(self.inputs, states)
            if type(new) is not type(self.adapter):
                new.restore(self.adapter.state())
                self.adapter = new
            return self.adapter
        keys = frozenset(climate.attributes) if climate is not None else frozenset()
        if self._fallback_keys is not None and self.adapter is not None:
            if not keys > self._fallback_keys:
                return self.adapter  # same (or fewer) attributes: the fallback stays
            new = resolve_adapter(self.inputs, states)  # grown: once more, then final
            self._final = True
        else:
            new = resolve_adapter(self.inputs, states)
            valid = is_valid_state(climate)
            if isinstance(new, ClimateFallback) and valid:
                self._fallback_keys, self._final = keys, False
            else:
                self._final = isinstance(new, _STATIC_ADAPTERS) or valid
        if self.adapter is None or type(new) is not type(self.adapter):
            if self.adapter is not None:
                new.restore(self.adapter.state())
            if self._pending is not None:
                new.restore(self._pending)
            self.adapter = new
        if self._final:
            self._pending = None
        return self.adapter

    def state(self) -> dict[str, Any] | None:
        """The state to persist (the restored one while no adapter was resolved)."""
        if self.adapter is None:
            return self._pending
        return self.adapter.state()
