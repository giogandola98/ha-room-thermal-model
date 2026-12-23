# Heatcast

**Heatcast — learns how each room heats and cools, and tells your heating when to start.**

[![HACS Custom](https://img.shields.io/badge/HACS-Custom-orange.svg)](https://hacs.xyz)
[![Release](https://img.shields.io/github/v/release/giogandola98/ha-heatcast)](https://github.com/giogandola98/ha-heatcast/releases)

> Formerly *Room Thermal Model*. The integration domain is still `room_thermal_model` and
> will change to `heatcast` at 1.0 with an automatic migration.

## What it does and why

Heatcast is a Home Assistant integration that **learns how each room heats up and cools
down** from your own history, and tells you **how many minutes of heating a room needs**
to reach a target temperature. Automations can then start heating at the right time
instead of at a fixed hour, so a room is warm when you arrive without heating it for
longer than necessary.

It works with **any `climate` entity** (TRVs, generic_thermostat, Versatile Thermostat,
smart thermostats…) and only reads standard Home Assistant attributes. It never controls
anything: it only exposes sensors.

## Features

- Learns a per-room thermal model (heating response, heat loss, emitter lag) from the
  recorder history, so it is useful from day one with a few days of data.
- Optional neighbouring-room term, so a room warmed by the rooms next to it is not
  mistaken for a very well insulated one.
- Forecasts the preheat minutes needed to reach a target, using the weather forecast
  when available.
- With an arrival-time sensor: the latest time to start heating, the temperature
  expected at arrival, and a latching "preheat now" binary sensor.
- Corrects the full-power prediction using the real heat-ups it has observed, and
  reports a model maturity score.
- Handles thermostatic valves, setback schedules, dead sensors and implausible fits.
- Services to retrain, reset and export diagnostics; diagnostics download is supported.
- Translations: English, German, French, Italian.

## Requirements

- Home Assistant 2026.1 or newer.
- The `recorder` integration (for the history import).
- At least one `climate` entity. An outdoor temperature source (sensor and/or weather
  entity) is strongly recommended.

## Installation

### HACS (custom repository)

HACS → ⋮ → **Custom repositories** → `https://github.com/giogandola98/ha-heatcast`,
category **Integration** → install → restart Home Assistant.

### Manual

Copy `custom_components/room_thermal_model/` into the `custom_components` folder of your
Home Assistant configuration directory and restart. (The folder keeps its current name
until the domain changes at 1.0.)

## Configuration

One config entry per zone. Settings → Devices & services → Add integration →
**Heatcast**.

| Input | Required | Notes |
|---|---|---|
| Zone name | yes | used for entity ids |
| Climate entity | yes | `current_temperature`, `hvac_action`, target `temperature`, HVAC mode |
| Room temperature sensor | no | overrides the climate's temperature (e.g. a sensor away from the radiator) |
| Heating effort sensor (%) | no | valve opening / heating demand 0–100 %; otherwise `hvac_action` is used (heating = 100 %, idle/off = 0 %); if the climate has no `hvac_action`, "mode on and target > current" |
| Heat source | no | on while the boiler / heat pump really produces heat (binary sensor, switch, or a numeric sensor such as the burner power: > 0 = on). Recommended with a central boiler: thermostats often report `heating` while the boiler is idle. Heating counts only while it is on |
| Outdoor temperature sensor | no | current value and history |
| Weather entity | no | forecast for the preheat window (hourly → twice daily → daily) and outdoor fallback |
| Outdoor temperature source | no | `sensor` (default: the sensor, the weather as fallback), `weather` (the weather entity's temperature, the sensor as fallback) or `min` (the lower of the two). An outdoor sensor in direct sun reads several degrees too high in the afternoon (never too low), which makes the room look far better insulated than it is: use `min` or `weather` then. After a change, the data older than the recorder history (10 days by default) is kept, but keeps its outdoor value only at night (sun below −3°), when a sun-warmed sensor and the weather agree |
| Neighbouring room sensors | no | temperature sensors of the adjacent rooms (all of them must have a value; their mean is used). See *How it works*. When they are added, the neighbour temperatures of data older than the recorder history are rebuilt from the hourly long-term statistics |
| Arrival sensor | no | any timestamp sensor (e.g. `sensor.house_next_return_eta` from [Homeward](https://github.com/giogandola98/ha-homeward)); enables preheat start / preheat now |

Options: target temperature (fixed, default 20.5 °C; follow the climate's target; or a
climate preset temperature; or the value of a sensor), preheat preset (`comfort`), target
sensor, data half-life (21 days),
history window (30 days), update interval (5 min), hold after the arrival time (30 min),
maximum sensor age (360 min), preheat quantile (0.8).

**Target modes and setback schedules.** "Follow the climate's target" uses the setpoint
the climate has *right now*. With a schedule that lowers the setpoint while nobody is
home (e.g. eco 18 °C while the room is at 19 °C), the zone sees no need to heat: preheat
minutes are 0 with reason `setpoint_below_current`, and preheat start / preheat now never
fire. After 24 hours in that state with an arrival sensor, a repair issue suggests the
preset mode. **"Thermostat preset temperature"** reads the climate's
`preset_temperatures` attribute (Versatile Thermostat): the target is
`preset_temperatures.<preset>_temp` of the configured preheat preset (default
`comfort`), whatever preset is active; without that attribute the fixed target is used.
**"Value of a sensor"** reads a numeric sensor, `number` or `input_number` (°C, else the
system unit) as the target, so the preheat can aim at what your schedule wants at the
expected arrival (e.g. a template that picks the day or night preset temperature from the
arrival time); while it is unavailable the fixed target is used.

**Setback floor.** When the climate's current setpoint is below the room temperature, the
thermostat holds it: the predicted cooling before a preheat (and the temperature at
arrival) does not go below that setpoint, so the preheat starts from the setback
temperature rather than from a room that has cooled towards the outdoor temperature.

**Dead sensors.** The indoor temperature counts as missing when the entity providing it
has not reported for longer than the maximum sensor age (`last_reported`, which also
moves when an unchanged value is reported); the zone then reports `no_temperature`. The
same limit applies, per entity, to the history import.

The history import replays the recorder: between state changes the last states are
carried forward for at most 15 minutes. Longer silences (Home Assistant down, recorder
gaps) are treated as missing data, like in live operation.
Without any outdoor source the model still works but cannot follow the weather, so
expect larger errors.

## Entities and attributes

Per zone:

| Entity | Content |
|---|---|
| `sensor.<zone>_preheat_minutes` | minutes of heating needed to reach the target (central estimate, corrected on real heat-ups); unknown while learning, when unreachable or without outdoor data (attribute `reason`, e.g. `unreachable`, `no_outdoor`). Attributes `minutes_p50`, `minutes_p80`, `minutes_full_power`, `band_correction_minutes` |
| `sensor.<zone>_hold_cost` | K/h the zone loses at the target at the current outdoor temperature (what heating must supply to hold it); attribute `duty_percent` = share of full heating power |
| `sensor.<zone>_max_reachable_temperature` | highest temperature reachable at the outdoor temperature averaged over the preheat window, capped at the climate's `max_temp` (30 °C when unknown); unknown while the model is unreliable (attribute `reliable`); the uncapped model value is in the `details` attribute of the preheat sensor as `t_infinity_c` |
| `sensor.<zone>_model_maturity` | 0–100 %; attributes `rmse_c`, `baseline_rmse_c` (held-out, 3 h ahead: model and "stays the same" baseline), `duration_mae_minutes` (held-out heat-ups), `p80_coverage` (share of logged heat-ups done within the cautious value), `heating_hours`, `cooling_hours`; `rmse_4h_c` / `baseline_rmse_4h_c` / `episode_bias_minutes` are kept for compatibility and are empty with the v1 model |
| `sensor.<zone>_preheat_start` | latest time to start heating to be at the target on arrival (only with an arrival sensor). The room keeps cooling until then, so it is computed from the temperature the room will have at the start time, not the current one. When the target is unreachable it aims at 0.5 K below the max reachable temperature instead |
| `binary_sensor.<zone>_preheat_now` | on when it is time to start heating (only with an arrival sensor). It latches: once on it stays on until the arrival, also if the room reaches the target early or the arrival sensor is unknown for one or two updates. It is released when the arrival moves more than 30 min later than the arrival it latched on (attribute `arrival_at_latch`), when the arrival stays unavailable for more than two updates before its time (someone came home), or `arrival_hold_minutes` (option, default 30) after an arrival time that passed without anybody arriving. The latch survives a restart. Attributes: `arrival`, `preheat_start`, `arrival_at_latch`, `hold_until`, `lead_minutes` |
| `sensor.<zone>_arrival_temperature` | temperature expected at the arrival without preheating, not below the setback setpoint (only with an arrival sensor; unknown while the model is unreliable) |
| `sensor.<zone>_time_constant`, `_heating_rate`, `_dead_time` | diagnostic: learnt parameters; **unknown while the model is unreliable** (attribute `reliable`, the raw value in `raw_value`). With neighbouring rooms the time constant is the total one (1/b) and has the attributes `neighbor_weight`, `outdoor_time_constant_hours` and `neighbor_time_constant_hours` |

When the target is unreachable, `sensor.<zone>_preheat_minutes` stays unknown with reason
`unreachable`, while preheat start and preheat now still work as described above.

The `reason` attribute of the preheat sensors explains why there is no value: for example
`setpoint_below_current` (target followed from the climate, whose current setpoint is
below the room temperature: no preheat; see the setback note above),
`unreachable` (the target is above the max reachable temperature), `no_neighbor` (the
zone is coupled to its neighbours but none of their temperatures is known), `no_outdoor` (the
model needs outdoor data but none is available: no sensor, no forecast and no reference
learnt yet) or `unreliable` (the learnt parameters failed the plausibility check; the
diagnostics show `unreliable_reason`).

## Services

`room_thermal_model.retrain`, `room_thermal_model.reset` and
`room_thermal_model.export_diagnostics`. Each accepts an optional `entity_id` (any entity
of the zone, multiple allowed) and an optional `config_entry_id`; a call without a target
acts on every zone. Diagnostics download is also supported.

`retrain` merges the recorder history into the stored data (the recorder wins where it
has data, so data older than the recorder retention is kept); `replace: true` discards the
stored data and rebuilds it from the recorder only. After an upgrade the history is merged
once automatically, which fills in the climate setpoint of data recorded before the
setpoint was tracked.

### Example: start heating in time

```yaml
automation:
  - alias: Living room preheat
    triggers:
      - trigger: state
        entity_id: binary_sensor.living_room_preheat_now
        to: "on"
    actions:
      - action: climate.set_preset_mode
        target:
          entity_id: climate.living_room
        data:
          preset_mode: comfort
```

With Homeward's VTherm blueprint, set the blueprint's "preheat minutes
sensor" input to `sensor.<zone>_preheat_minutes`.

## How the model works

Each zone is modelled as a single thermal mass that gains heat from the heater and loses
it to the outside (a lumped *RC* model), on a 5-minute grid:

```
ΔT/Δt = a · effort(t − dead time) − b · (T_room − T_outdoor) + c
```

| Parameter | Meaning |
|---|---|
| `a` (K/h) | how fast the heater warms the room at full effort |
| `b` (1/h) | heat loss to the outside — time constant τ = 1/b |
| `c` (K/h) | internal and solar gains |
| dead time (min) | lag before the radiator starts warming the room |

With **neighbouring room sensors** the zone also exchanges heat with the rooms next to
it: `T_outdoor` becomes the environment temperature `(1 − w) · T_outdoor + w · T_neighbours`
(`w` = share of the losses that go to the neighbours, `b` = total loss rate). A room colder
than its neighbours is warmed by them; without this term the model sees it as an
extremely well insulated room (a time constant of hundreds of hours). `w` is chosen
among 0, 0.1 … 0.9 by the 4-hour forecast error with the neighbours frozen at their
temperature at the start of each forecast, which is also how the preheat, coast and hold
cost predictions treat them (their future temperature is unknown). A larger `w` must
lower that error by 2 %, otherwise the zone stays uncoupled.

- **Learning** uses *all* history, not only preheat sessions: periods with the heater off
  teach heat loss, periods with it on teach heating power. A weighted least-squares fit
  drops sustained anomalies such as an open window (residuals far outside the usual
  spread for 15 minutes or more), and recent data weighs more (half-life 21 days). Many
  room sensors only report when the temperature changed by ~0.1 K (or once an hour): for
  fitting, the readings are interpolated linearly between those changes (up to 3 h), so a
  slow room is not mistaken for one whose temperature never moves. On first start the recorder history is imported, so
  the model is useful from day one if you have a few days of history.
- **Thermostatic valves**: a thermostat (or Versatile Thermostat over TRVs) keeps
  reporting `heating` for hours while the valve only trickles to hold the setpoint, or
  while the boiler is idle. Inside every heating period, the part after the room reached
  its highest temperature is therefore not learnt from, and neither is reported heating
  while the room sits within 0.6 K below the climate's current setpoint (the valve is
  throttling). Because the setpoint is followed over time, an overnight eco regulation
  followed by the morning climb to comfort is handled correctly; history recorded without
  a setpoint falls back to a band below the heating period's top. The full heating power is also
  measured directly on real heat-ups (the room was idle, then warmed up); when the
  regression disagrees by more than 30 %, that measured rate is used. When the data
  cannot identify the heat loss, the time constant comes from free-cooling periods.
- **Plausibility**: if the learnt parameters are physically implausible (full heating
  would settle more than 150 K above the outdoor temperature, or the heat loss cannot be
  identified) the zone reports **unreliable**: no preheat value, maturity 0.
- **Preheat minutes** come from the exact solution of the model. The heat takes the dead
  time `d` to arrive, so the room first coasts (no heating) for `d` minutes to a
  temperature `T_d`; then `t = d + τ · ln((T∞ − T_d) / (T∞ − T_target))`. `T∞` is the
  highest temperature the room can reach with the heater at full effort. It uses the
  outdoor temperature averaged over the preheat window: from the weather forecast when
  available, otherwise the current outdoor value, otherwise the model's reference
  outdoor temperature. The linear model alone would let `T∞` climb far above anything a
  room reaches (40 °C and more), so the maximum reachable temperature is capped at the
  climate's `max_temp` (its highest setpoint) or, when the climate does not report one,
  at 30 °C. If that capped value is below the target, the zone reports **unreachable**.
  When the room coasts up to the target by itself during the dead time, no heating is
  needed (0 minutes). For a preheat that starts later (preheat start), the outdoor
  temperature at that time comes from the forecast, not from the current reading.
- **Correction on real heat-ups.** The model assumes full power until the target, but a
  thermostatic valve throttles over the last ~0.5-1 K and a boiler cycles, so real
  heat-ups take longer. Every real heat-up (heating after ≥ 1 h idle, rising ≥ 0.8 K;
  pauses up to 15 min belong to it) is logged with the time it took to reach
  min(setpoint, its top) − 0.3 K and the full-power minutes the model predicted for it
  with the parameters it had before the heat-up started. The preheat minutes are the
  full-power minutes times a quantile of the last 60 `actual / predicted` ratios (newer
  ones weigh more), pooled with a neutral prior worth 5 heat-ups (median 1.0, 80th
  percentile 1.25) and limited to 0.7-2.0: the central value uses the median, the
  cautious one (`minutes_p80`) the 80th percentile. With no heat-ups logged yet the
  prior alone applies. The preheat start uses the quantile set by the `lead_quantile`
  option (0.8).
- **Maturity** scores the model on data it was not fitted on (rolling origin: refitted
  on the data before each held-out block): its 3-hour-ahead temperature forecasts
  against what really happened and against a naive "temperature stays the same"
  baseline, and its full-power heat-up minutes on the real heat-ups of the block. With
  logged heat-ups it also reports the share done within the cautious value.

Ideas for the dead-time detection, cooling-curve cross-check and forecast averaging come
from [Ecronika/ha-preheat](https://github.com/Ecronika/ha-preheat) (MIT, © 2025 Ecronika).

## Limitations

- One thermal mass per zone: strong solar gains are only captured on average. Adjacent
  rooms are captured through the neighbouring room sensors, held at their current
  temperature in predictions (they usually heat and cool with the zone, so long
  predictions while the whole house cools are somewhat optimistic).
- The heating effort from `hvac_action` is on/off; a real valve-opening sensor gives
  more precise results.
- Without an outdoor source, preheat estimates cannot adapt to the weather.

## Troubleshooting and diagnostics

- Check the `reason` attribute of the preheat sensors (see above) to see why there is no
  value, and the `reliable` attribute of the parameter sensors.
- Download diagnostics from Settings → Devices & services → Heatcast → zone, or call
  `room_thermal_model.export_diagnostics`.
- Changing the input sensors via **Reconfigure** keeps the stored data, drops only the
  learnt parameters and merges the recorder history of the new inputs over the stored
  data (the recorder wins where it has data); the next fit relearns the parameters.
- To relearn from scratch, call `room_thermal_model.retrain` with `replace: true`, or
  `room_thermal_model.reset`.
- A diagnostics dump can be refit and scored offline with
  `python -I scripts/replay/replay_fit.py diag_zone.json`.

## Contributing and development

```bash
pip install -r requirements_test.txt
pytest                                  # pure model tests (no HA) + integration tests
ruff check . && ruff format --check .   # lint and formatting
python scripts/simulate.py --days 30    # synthetic rooms: learning curve
```

The model core (`rtm_core/`) is pure standard-library Python behind a `ThermalModel`
interface, so it can be tested alone or replaced by another backend.

Issues and pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and
the [Code of Conduct](CODE_OF_CONDUCT.md); questions and ideas go to
[Discussions](https://github.com/giogandola98/ha-heatcast/discussions), and security issues
are reported privately as described in [SECURITY.md](SECURITY.md). AI-assisted
contributions are welcome under the [AI policy](AI_POLICY.md).

## License

MIT, see [LICENSE](LICENSE).
