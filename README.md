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

- Learns a per-room thermal model (heating power, heat loss, exchange with the rooms
  next to it, emitter lag) from the recorder history and up to two years of hourly
  long-term statistics, so it is useful from day one.
- Optional neighbouring-room term, so a room warmed by the rooms next to it is not
  mistaken for a very well insulated one.
- Forecasts the preheat minutes needed to reach a target, using the weather forecast
  when available.
- With an arrival-time sensor: the latest time to start heating, the temperature
  expected at arrival, and a latching "preheat now" binary sensor.
- Corrects the full-power prediction using the real heat-ups it has observed, and
  reports a model maturity score.
- Handles thermostatic valves, setback schedules, dead sensors and implausible fits.
- Keeps its own hourly archive (two years) next to a 14-day, 5-minute record, so old
  seasons keep counting after the recorder has purged them.
- Services to retrain, back-fill statistics, reset and export diagnostics; diagnostics
  download is supported.
- Translations: English, German, French, Italian.

## Requirements

- Home Assistant 2026.1 or newer.
- The `recorder` integration (for the history import and the long-term statistics
  back-fill).
- A room temperature sensor or a `climate` entity per zone (and, for a heated zone
  without a climate, a heat-source entity). An outdoor temperature source (sensor and/or
  weather entity) is strongly recommended.

## Installation

### HACS (custom repository)

HACS → ⋮ → **Custom repositories** → `https://github.com/giogandola98/ha-heatcast`,
category **Integration** → install → restart Home Assistant.

### Manual

Copy `custom_components/room_thermal_model/` into the `custom_components` folder of your
Home Assistant configuration directory and restart. (The folder keeps its current name
until the domain changes at 1.0.)

## Upgrade from 0.5

0.6.0 is a beta: install it from HACS with *Show beta versions* switched on. The upgrade
is automatic on the first start; nothing has to be reconfigured.

What is migrated:

- **Config entries**: unchanged inputs and options; two new settings take their
  defaults (emitter type *radiator*, house scenario *auto*).
- **Entities**: the same entity ids and unique ids; `preheat_now` keeps its latch.
- **Stored data**: the 5-minute history of 0.5 (up to 30 days) becomes hourly archive
  rows, its last 14 days stay as the fine 5-minute record, and the logged heat-ups
  carry over to the heat-up log. The 0.5 parameters are mapped to the new model until
  the first refit, so the sensors do not go unknown.
- **History**: the recorder history is merged once, and the hourly long-term statistics
  of the room, outdoor, neighbour and effort sensors back-fill the archive for up to
  730 days (only with a separate room temperature sensor: a climate entity has no
  statistics).

**Backup.** The untouched 0.5 data are kept in
`.storage/room_thermal_model.<entry_id>.v1_backup` for 30 days of operation (720
successful hourly runs; time with Home Assistant switched off does not count), then
deleted. The new data live in `.storage/room_thermal_model.<entry_id>` (store version 2)
and `.storage/room_thermal_model.<entry_id>.archive`.

**Downgrade to 0.5.** 0.5 cannot read the version 2 store, and 0.6 never overwrites a
store from a newer release (setup fails with a repair issue instead). To go back:

1. Stop Home Assistant.
2. For every zone, copy `.storage/room_thermal_model.<entry_id>.v1_backup` over
   `.storage/room_thermal_model.<entry_id>` (copy, do not move: keep the backup).
   `<entry_id>` is the same in both names.
3. Install 0.5 and start Home Assistant. The `.archive` file is ignored by 0.5 and can
   stay.

The zone then restarts from its state at the upgrade. Upgrading to 0.6 again later
merges the archive that is still there, prefers the backup when 0.5 had started the zone
afresh, and keeps every archived hour.

Once the backup has been deleted (after the 30 days above) there is nothing left for 0.5
to read: to downgrade then, remove the zone, install 0.5 and add the zone again (it
learns afresh from the recorder history).

## Configuration

One config entry per zone. Settings → Devices & services → Add integration →
**Heatcast**. The flow has three short steps; everything else is in the options.
**Reconfigure** runs the same steps with the current values and never deletes the stored
data (after an input or emitter change only the parameters are learnt again).

**1. Room**

| Input | Required | Notes |
|---|---|---|
| Zone name | yes | used for entity ids |
| Room temperature sensor | one of the two | the room temperature (e.g. a sensor away from the radiator); two zones cannot share one |
| Climate entity | one of the two | `current_temperature`, `hvac_action`, target `temperature`, HVAC mode; the room temperature when no sensor is set; two zones cannot share one |
| Emitter type | yes (default radiator) | `radiator`, `convector` (or fan coil), `floor` or `unheated`. It sets the emitter-lag search range and the default longest preheat (360 min, 720 for `floor`); a wrong choice still fits, more slowly. `unheated` = a room without its own heat source: no heating step, no preheat (status `unheated`), only the coast and arrival temperature |

**2. Heating signal** (skipped for `unheated`). The form shows the signal it detected on
the thermostat: `climate_action` (`hvac_action`), `climate_fallback` (no `hvac_action`:
heating while mode on and target > current + 0.2 K), `vtherm_power` (Versatile Thermostat
power percentage: `on_percent` for over_switch, the valve opening for over_valve, the
power percentage for over_climate with valve regulation; a plain over_climate has none and
keeps `climate_action`, i.e. `hvac_action`; Versatile Thermostat attributes that appear
after the climate's first state switch the zone once) or `none` (no thermostat: the heat
source is the signal). The choice is made once per zone, when the climate is first
available.

| Input | Required | Notes |
|---|---|---|
| Climate entity | pre-filled | as in step 1; without it a heat source is required |
| Heat source | no | on while the boiler / heat pump really produces heat (binary sensor, switch, or a numeric sensor such as the burner power: > 0 = on). Recommended with a central boiler: thermostats often report `heating` while the boiler is idle. Heating counts only while it is on. Without a climate it is the heat signal itself |
| Heating demand sensor (%) | no | valve opening / heating demand 0–100 %; the climate when it is unavailable |
| Heat source power sensor | no | power (or supply temperature) of a modulating source: heat = the climate's demand × power / its running 95th percentile. Its learnt scale is kept across restarts |

**3. Surroundings** (all optional)

| Input | Notes |
|---|---|
| Outdoor temperature sensor | current value and history |
| Weather entity | forecast for the preheat window (hourly → twice daily → daily) and outdoor fallback |
| Outdoor temperature source | `auto` (default for new zones), `sensor` (the sensor, the weather as fallback; zones set up before 0.6 keep it), `weather` (the weather entity's temperature, the sensor as fallback) or `min` (the lower of the two). An outdoor sensor in direct sun reads several degrees too high by day (never too low), which makes the room look far better insulated than it is. `auto` is immune to it: with a weather entity it uses the weather plus the sensor's mean difference to it at night (last 7 days, sun below −3°), the forecast included; without one it caps the sensor's daytime readings at its shade line (from its sunrise to its sunset reading; before sunset along the mean slope of the last sunny days) + 1 K, but only once the sensor is found in the sun: on 3 of the last 14 days the excess over that line peaked near solar noon and was large already before noon for the sun's height. A shaded sensor's own afternoon warming does not count, so it is left alone. A repair says when the sensor is in the sun. The stored data holds the raw sensor and weather side by side, so a change keeps all data and only refits |
| Neighbouring room sensors | temperature sensors of the adjacent rooms (the mean of those that currently have a value, each corrected for its usual offset, is used). The form lists the room sensors of your other zones. See [How it works](#how-it-works). When they are added, the neighbour temperatures of data older than the recorder history are rebuilt from the hourly long-term statistics |
| Window sensors | optional window / door contacts (`on` or `open` = open). While one reports open the zone is `window_open`; with or without them, openings are also detected from the temperature (another window, a contact that missed it; see *Open windows* under [How it works](#how-it-works)) |
| Main window direction | optional, one of eight compass points (also an option). The sun gain is then weighted by how much sun reaches that facade; without it the sun on a horizontal surface is used. See *Sun* under [How it works](#how-it-works) |
| Arrival sensor | any timestamp sensor (e.g. `sensor.house_next_return_eta` from [Homeward](https://github.com/giogandola98/ha-homeward), offered when present); enables preheat start / preheat now |

Options: target temperature (fixed, default 20.5 °C; follow the climate's target; or a
climate preset temperature; or the value of a sensor), preheat preset (`comfort`), target
sensor, preheat quantile (0.8), house scenario (`auto`, `together`, `alone`; see
[House scenario](#house-scenario)), longest preheat (60–2880 min; left at its default it
follows the emitter type: 360 min, 720 for floor heating), archive retention (730 days,
90–730), data half-life (21 days), history window (30 days), update interval (5 min),
hold after the arrival time (30 min), maximum sensor age (360 min), outdoor temperature
source and main window direction (both also in reconfigure). Options the form does not
show are kept. Lowering the
archive retention deletes the older hours.

**Heat signal of existing data.** At the upgrade the recorder history (10 days by
default) is merged again through the zone's adapter, so a Versatile Thermostat zone
with a percentage (over_switch, over_valve, over_climate with valve regulation) learns from
it; the parameters are refitted once. Hours older than the
recorder retention keep the on/off `hvac_action` effort they were recorded with.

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
same limit applies, per entity, to the history import. For the indoor and the neighbour
sensors the limit is learnt from the sensor's last 50 reporting gaps: the larger of 3 × their
90th percentile and 1.5 × the longest gap (at least 30 min), never above the maximum sensor
age, which stays the cap (and the limit until enough gaps are known). The gaps learnt from
the recorder history at start-up are adopted, and the learnt gaps are stored with the
zone, so a restart leaves no blind period. Sensors
that report only on change (quiet for hours, then a burst), or that re-report an unchanged
value rarely, look slow to the tracker and fall back towards the cap. A long outage inside the last 50 gaps also widens the limit to the cap.

**Neighbour mean.** The neighbour temperature is the mean of the neighbours that have a
current value, each minus its offset (its 30-day mean minus the mean of all neighbours over
the hours where every one reported), so a sensor dropping out neither shifts the mean nor
disables the coupling; it is missing only when no neighbour is current. The offsets are
stored and rebuilt daily from the long-term statistics, and the statistics back-fill uses
the same rule, so live and back-filled hours agree.

The history import replays the recorder: between state changes the last states are
carried forward for at most 15 minutes. Longer silences (Home Assistant down, recorder
gaps) are treated as missing data, like in live operation.
Without any outdoor source the model still works but cannot follow the weather, so
expect larger errors.

## Entities and attributes

Per heated zone (an `unheated` zone has only the arrival temperature, the time constant,
the model status and the maturity: it never pre-heats):

| Entity | Content |
|---|---|
| `sensor.<zone>_model_status` | **the one entity automations should gate on**: `learning` (no parameters yet; the preheat uses the emitter prior), `provisional` (parameters, but fewer than 5 heat-ups or predictions not yet better than "stays the same"), `ready`, `stale` (no usable data for 7 days), `unreliable` (the plausibility check failed), `no_temperature`, `no_outdoor`, `window_open` (a window is open now, reported by a window sensor or detected; the preheat minutes keep their last value meanwhile). Gate your own automations on `ready` or `provisional`. Attributes `reasons` (e.g. `no_heating_contrast`, `neighbor_lost`, `input_missing`, `heat_signal_never_on`, `sibling_unavailable`), `missing_inputs`, `preheat_reason` (the `reason` of the preheat sensors), `heat_signal_never_on`, `maturity` |
| `sensor.<zone>_preheat_minutes` | minutes of heating needed to reach the target (central estimate, corrected on real heat-ups); unknown while learning, when unreachable or without outdoor data (attribute `reason`, e.g. `unreachable`, `no_outdoor`). Attributes `minutes_p50`, `minutes_p80`, `minutes_p90` (calibrated quantiles), `scenario` (the house scenario actually simulated: `together`, `alone`, or `frozen` while the zone has no validated model of the rest of the house; see [House scenario](#house-scenario)), `minutes_alone` / `minutes_together` (the heat-up under each scenario; empty without that model), `minutes_p80` / `minutes_p90` are never below `minutes_together`, `confidence` (`high` = ready, `medium` = provisional, `low` otherwise), `capped`, `minutes_full_power`, `band_correction_minutes` |
| `sensor.<zone>_hold_cost` | K/h the zone loses at the target at the current outdoor temperature (what heating must supply to hold it); attribute `duty_percent` = share of full heating power |
| `sensor.<zone>_max_reachable_temperature` | highest temperature reachable at the outdoor temperature averaged over the preheat window, capped at the climate's `max_temp` (30 °C when unknown); unknown while the model is unreliable (attribute `reliable`); the uncapped model value is in the `details` attribute of the preheat sensor as `t_infinity_c` |
| `sensor.<zone>_model_maturity` | 0–100 %; attributes `rmse_c`, `baseline_rmse_c` (held-out, 3 h ahead: model and "stays the same" baseline), `duration_mae_minutes` (held-out heat-ups), `p80_coverage` (share of logged heat-ups done within the cautious value), `heating_hours`, `cooling_hours`; `rmse_4h_c` / `baseline_rmse_4h_c` / `episode_bias_minutes` are kept for compatibility and are empty with the v1 model |
| `sensor.<zone>_preheat_start` | latest time to start heating to be at the target on arrival (only with an arrival sensor). The room keeps cooling until then, so it is computed from the temperature the room will have at the start time, not the current one. When the target is unreachable it aims at 0.5 K below the max reachable temperature instead |
| `binary_sensor.<zone>_preheat_now` | on when it is time to start heating (only with an arrival sensor). It latches: once on it stays on until the arrival, also if the room reaches the target early or the arrival sensor is unknown for one or two updates. It is released when the arrival moves more than 30 min later than the arrival it latched on (attribute `arrival_at_latch`), when the arrival stays unavailable for more than two updates before its time (someone came home), or `arrival_hold_minutes` (option, default 30) after an arrival time that passed without anybody arriving. The latch survives a restart. Attributes: `arrival`, `preheat_start`, `arrival_at_latch`, `hold_until`, `lead_minutes` |
| `sensor.<zone>_arrival_temperature` | temperature expected at the arrival without preheating, not below the setback setpoint (only with an arrival sensor; unknown while the model is unreliable). Attributes `low_c` / `high_c` (the band the arrival temperature falls in 8 times out of 10; it widens with the time to the arrival), `with_preheat_c` (the temperature at the arrival when the preheat starts at preheat start: the target when it is reached in time, lower when the target is unreachable or the start is limited by the longest preheat; empty for an unheated zone), `low_confidence` (true when the arrival is more than 24 h ahead: the part of the prediction with the least evidence) |
| `sensor.<zone>_time_constant`, `_heating_rate`, `_dead_time` | diagnostic: learnt parameters; **unknown while the model is unreliable** (attribute `reliable`, the raw value in `raw_value`). With neighbouring rooms the time constant is the total one (1/(b_o + k_n)) and has the attributes `neighbor_weight`, `outdoor_time_constant_hours` and `neighbor_time_constant_hours`; the time constant and the dead time also show `emitter_lag_minutes` |
| `sensor.<zone>_outdoor_used` | diagnostic, disabled by default: the outdoor temperature the model uses now; attributes `sensor_c`, `weather_c`, `outdoor_mode`, `offset_k` (night offset sensor − weather), `sun_excess_k` (the sensor's daytime excess on the third sunniest of the last 14 days) and `sun_exposed` (empty until measured) |
| `binary_sensor.<zone>_window_suspected` | diagnostic, disabled by default: on while a window is open now, reported by a window sensor or detected from a fall faster than the model explains (the same condition as the status `window_open`); unknown without data |

### House scenario

Zones find each other: a zone whose room sensor is one of this zone's neighbouring room
sensors is a *sibling*. Heatcast then learns a small model of the rest of the house (the
neighbours warm up when the siblings heat) from the siblings' own heating signal, and
uses it only where, on this zone's past data, it predicts better than holding the
neighbours at their current temperature, separately for 3, 6, 12 and 24 hours ahead.
The option *house scenario* says what the siblings do during a preheat:

- `together`: the siblings pre-heat with this zone (at their recent share of heating);
- `alone`: only this zone heats;
- `auto` (default): `together` when a heated sibling uses the same arrival sensor, else
  `alone`. An unheated sibling never counts.

`sensor.<zone>_preheat_minutes` reports in `scenario` the scenario actually simulated.
It is `frozen` (neighbours held at their current temperature, as in earlier releases)
while the zone has no such model or the heat-up is longer than the hours it was
validated for, so its value changes once the model is learnt. With `frozen` the
heat-up minutes, leads and coasts are the same as without siblings. Compared with
0.6.0b0, a target the simulation reaches within 48 h is no longer `unreachable` only
because the steady state at full heat lies just below it, and with the house model on
`max_reachable_temperature` is the steady state of the whole house under the scenario.
`together` uses the siblings' share of heating over the last 14 days; when they did not
heat at all it is unknown and the heat-up is never shorter than with frozen
neighbours. A sibling whose heating is switched off (HVAC mode off) does not count for
`auto`. The lead of preheat start uses the same scenario and corrections as the preheat
minutes.

Zones start in any order. After a restart a zone keeps its learnt house model (and the
siblings' share of heating stored with it) until its siblings are loaded again: a fit
that runs before them refits the zone but not the house model. A house model kept like
this for more than 7 days without its siblings is dropped (frozen neighbours), and so
is one whose zone loses its neighbour coupling. When a sibling loads,
`auto` follows at once and the zones next to it refit with its signal about 30 s later
(once, however many zones load together, and only when the signal changed). A heated sibling that stays unloaded for more
than an hour adds the reason `sibling_unavailable` to `sensor.<zone>_model_status`.
A neighbouring sensor that belongs to no Heatcast zone counts as a room that does not
heat with this zone (its share of heating is 0); the house model is still used only
where it beats holding the neighbours at their current temperature.

When the target is unreachable, `sensor.<zone>_preheat_minutes` stays unknown with reason
`unreachable`, while preheat start and preheat now still work as described above.

**Longest preheat.** Preheat start never comes more than the *longest preheat* option
(360 minutes by default) before the arrival. A slow room that needs more still shows its
computed minutes in `sensor.<zone>_preheat_minutes` (attribute `capped: true`) and
starts exactly that long before the arrival, with reason `beyond_horizon`; raise the
option for such a room. The simulation itself looks 48 hours ahead: a target the room
only reaches later than that also gives `beyond_horizon` (minutes unknown) rather than
`unreachable`, which is kept for a target above the maximum reachable temperature.

The `reason` attribute of the preheat sensors explains why there is no value: for example
`setpoint_below_current` (target followed from the climate, whose current setpoint is
below the room temperature: no preheat; see the setback note above),
`unreachable` (the target is above the max reachable temperature), `beyond_horizon`
(the heat-up needs more than the longest preheat option, or more than 48 hours; see
above), `no_neighbor` (the
zone is coupled to its neighbours but none of their temperatures is known), `no_outdoor` (the
model needs outdoor data but none is available: no sensor, no forecast and no reference
learnt yet) or `unreliable` (the learnt parameters failed the plausibility check; the
diagnostics show `unreliable_reason`).

**Repairs.** Besides the issues described above (setpoint below the room for 24 hours, data from
a newer version), a zone raises:

- *input missing*: one issue per input entity that no longer exists (deleted or renamed
  in the entity registry). The zone keeps working with its other inputs and lists the
  entity in `missing_inputs`. An input whose integration is not loaded yet (or that is
  disabled) is not reported, and nothing is checked before Home Assistant has started,
  so a restart never raises and clears it. It goes away when the entity is back, the
  zone no longer uses it, or the zone is removed.
- *heat signal never on*: in the last 14 days at least 12 cold days (daily mean outdoor
  below 12 °C) and the heat signal never on (from the fine data and the hourly archive).
  Never for an unheated zone, never in summer, not while the thermostat's HVAC mode is
  `off` (heating switched off on purpose) and not for a thermostat without `hvac_action`
  (its effort is only inferred). A Versatile Thermostat stopped by its auto start/stop
  (state `off`, requested mode still on) keeps the last result. It goes away once heating is seen.

## Services

`room_thermal_model.retrain`, `room_thermal_model.backfill_statistics`,
`room_thermal_model.reset` and `room_thermal_model.export_diagnostics`. Each accepts an
optional `entity_id` (any entity of the zone, multiple allowed) and an optional
`config_entry_id`; a call without a target acts on every zone. Diagnostics download is
also supported.

`retrain` merges the recorder history into the stored data (the recorder wins where it
has data, so data older than the recorder retention is kept), back-fills the archive
from the long-term statistics and refits (the back-fill re-reads up to 730 days of
hourly statistics per zone: one database query, which can take a while on a large
database); `replace: true` discards the stored 5-minute
data and rebuilds it from the recorder only (the hourly archive stays). After an upgrade
the history is merged once automatically.

`backfill_statistics` re-imports the hourly long-term statistics into the archive and
refits; `days` (1–730, default 730) limits it to the last days. Hours Heatcast observed
itself are never overwritten (only their missing outdoor or neighbour values are filled);
hours imported before are replaced, never duplicated. It runs by itself on the first
setup and after the upgrade from 0.5; when the statistics cannot be read (database
busy or broken) nothing is imported, a warning is logged and a full back-fill stays
pending: it runs again at the next start (the response then has `failed: true`). Run it
after changing the outdoor or neighbour sensors to rebuild those columns of the older
data from the new sensors. The response gives, per zone, the hours imported (`rows`) and
the hours that were new (`new`).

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

## How it works

Each zone is a room whose temperature `T` is driven by the heat its emitter gives off
and by its exchanges with outdoors and with the rooms next to it:

```
dq/dt = (u(t − d) − q) / τ_h                                emitter
dT/dt = a·q − b_o·(T − T_out) − k_n·(T − T_nb) + c + s·I_sun          room
```

| Symbol | Meaning |
|---|---|
| `u` (0–1) | heating effort: the effort sensor, else `hvac_action` (heating = 1), gated by the heat source when one is set |
| `q` | emitter state: `u` delayed by the dead time `d` and smoothed with the emitter time constant `τ_h` (a radiator warms up and keeps giving heat after switch-off) |
| `a` (K/h) | heating rate at full, settled output |
| `b_o` (1/h) | heat loss to outdoors |
| `k_n` (1/h) | exchange with the neighbouring rooms (`T_nb` = their mean; only with neighbour sensors) |
| `c` (K/h) | constant gains (people, appliances, warm flats next door), limited to ±0.5 K/h |
| `s` (K/h) | solar gain per unit of the sun index `I_sun` (optional, below) |

An optional term for an output that grows as it gets colder (weather-compensated boiler,
heat pump) is added only when it improves the forecasts (below).

**Sun.** `I_sun` is the clear-sky irradiance from the sun's height at your home's
location (Haurwitz, / 1000 W/m²) × `0.35 + 0.65·(1 − cloud)` when the weather entity
reports `cloud_coverage` (otherwise clear sky) × the share of the sun that reaches the
main window's facade when its direction is set. The fine record keeps the cloud
coverage, so the index is always computed from the raw data and a new window direction
applies to all of it. The term `s·I_sun` (`s ≥ 0`) is offered to the model selection
like the other optional terms and kept only when it lowers the cross-validated forecast
error by 3 %; when kept, predictions use the forecast's cloud coverage along the way
(once most of the recency-weighted archive carries cloud coverage; before that, e.g.
right after the upgrade, `s` was fitted mostly on the clear-sky index and predictions
use clear sky too). The term is decided once a day: rejected, it is not tried in
between and nothing else changes; selected, it is kept in between. It is not yet
validated on real data (built in December).

**Data.** Two tiers, both kept in the zone's store:

- a **fine record** of the last 14 days on a 5-minute grid (indoor, outdoor, effort,
  setpoint, neighbours, flags), used for the emitter lag, the heat-up log and the live
  state;
- an **hourly archive** of up to 730 days (temperature at the start and end of each hour,
  hourly means, valid minutes, flags), filled from the fine record every hour and, for
  the time before Heatcast was installed, from the recorder's long-term statistics,
  which the recorder never purges. An imported hour never replaces one Heatcast observed
  itself; an imported hour without a known heat signal is kept but not learnt from.

Many room sensors only report a change of ~0.1 K (or once an hour): between reports the
temperature is interpolated linearly (up to 3 h), so a slow room is not mistaken for
one whose temperature never moves.

**Learning.** The room equation is integrated over 1-hour windows (every 15 minutes on
the fine record, every archive hour), which turns it into a linear relation between
measured quantities; the parameters come from a weighted non-negative least-squares fit
(`a, b_o, k_n ≥ 0`). All data count, not only heat-ups: hours with the heating off teach
heat loss, hours with it on teach heating power. Archive hours weigh
`max(0.15, 0.5^(age / 60 days))`, so old seasons keep counting with a floor. Windows are
left out when they contain missing data, an excluded period, a sensor glitch (a jump of
more than 1.5 K), an open window (below), or a throttling thermostatic valve (reported
heating while the room sits just below its setpoint without climbing, or heating that
has no effect). The emitter
lag (`τ_h`, `d`) is chosen on a small grid by the 3-hour forecast error on the fine
record; a longer lag must win by 2 %. The neighbour exchange and the optional terms are
kept only when they lower the cross-validated forecast error by at least 3 %. The fit
takes under a second and runs every hour in the background.

**Open windows.** A window sensor that reports open marks the time it is open. Without
one (or when it misses an opening), a fall faster than `max(1.5 K/h, 4 × the modelled
loss)` for at least 10 minutes marks an opening, until the 10-minute slope is back
within twice the modelled one (a fast recovery once it is closed stays marked too), for
at most an hour at a time. The modelled loss is how fast the fitted model says the room
should cool right now, heat included: a fall while the heating is on counts in full,
while the valve throttles the heat does not count. Right after the heat stops, a room
whose air was warmer than its walls falls fast for a while: the threshold is raised by
the heating rate × the heat that just stopped (fading over 15 minutes), and a convector
zone needs the fall to last 15 minutes. A fall of less than 0.5 K in all is a sensor
step, not an opening. The first fit masks with provisional parameters (the base model
fitted once on the same rows); before any fit the live state uses only the 1.5 K/h
floor, and no opening starts within 30 minutes of the heating stopping. Marked rows are
left out of learning (a detected opening only while its rows are in the 14-day fine
record; older hours keep the hourly guard). While a window is open now (a sensor reports it, or a detected
opening still runs; once a sensor reports closed, the fall it reported does not keep it
open) the status is `window_open` and `preheat_minutes` keeps its last value. Each fit
masks with the parameters the previous one published, so a refit on the same data is
not strictly idempotent: the mask and the parameters settle after a refit or two.

**Stability and plausibility.** Parameters are published only when they are plausible
(full heating settles 3–80 K above the surroundings; total loss rate between 1/500 and 1
per hour); otherwise the previous good set stays in use and the zone says why. Once the
model is ready, a refit may move a parameter by at most 20 % per day unless the new set
forecasts clearly better.

**Predictions.** One forward simulation on 5-minute steps answers every question:

- **preheat minutes**: heating at full effort from now until the room crosses the
  target, using the weather forecast along the way (hourly → twice daily → daily →
  current outdoor → the archive's seasonal mean), simulated up to 48 hours; unreachable
  when the target is above the climate's `max_temp` (30 °C when unknown) or the maximum
  reachable temperature, `beyond_horizon` when it is not reached within 48 hours;
- **coast**: the room cooling with the heating off, not below a setback setpoint the
  thermostat holds;
- **preheat start**: the latest start time, found by bisection over the coast
  trajectory, so it uses the temperature the room will have when heating starts.

Neighbouring rooms are held at their current temperature in predictions.

**Correction on real heat-ups.** The simulation assumes full power until the target, but
a thermostatic valve throttles over the last ~0.5–1 K and a boiler cycles, so real
heat-ups take longer. Every real heat-up (heating after ≥ 1 h idle, rising ≥ 0.8 K;
pauses up to 15 min belong to it) is logged with the minutes it took and the minutes the
model predicted for it with the parameters it had before. The published minutes are the
simulated minutes times quantiles of the last 60 `actual / predicted` ratios (newer ones
weigh more), pooled with a neutral prior worth 5 heat-ups (median 1.0, 80th percentile
1.25) and limited to 0.7–2.0: `minutes_p50` uses the median, `minutes_p80` the 80th
percentile. The preheat start uses the quantile of the `lead_quantile` option (0.8).

**Maturity and status.** The model is scored on data it was not fitted on (rolling
origin over the archive): its 3-hour forecasts against a "temperature stays the same"
baseline, and its heat-up minutes against the logged heat-ups. The zone is `learning`
until it has parameters, `provisional` with fewer than 5 heat-ups or while it does not
beat that baseline, then `ready`; `stale`, `unreliable`, `no_temperature` and
`no_outdoor` say what is missing.

Ideas for the dead-time detection, cooling-curve cross-check and forecast averaging come
from [Ecronika/ha-preheat](https://github.com/Ecronika/ha-preheat) (MIT, © 2025 Ecronika).
The window balance and the per-cycle dead time follow SmartPI practice; the forward term
selection follows Bacher & Madsen (2011).

## Limitations

- **Beta.** 0.6.0 replaces the model and the storage of 0.5. Keep the backup (see
  [Upgrade from 0.5](#upgrade-from-05)) until you are happy with it.
- **Unheated rooms.** An `unheated` zone never predicts a preheat; its learnt
  parameters (and so its arrival temperature) need the neighbour coupling of a later
  release, because without heating contrast the fit is not reliable.
- **Emitters.** The emitter lag is searched on the grid of the emitter type (radiator:
  `τ_h` up to 60 min, dead time up to 20 min; floor: `τ_h` up to 6 h, dead time up to
  3 h).
- **Back-fill.** The long-term statistics exist only for sensors with a state class (a
  room temperature sensor, not a climate entity), and hold hourly means only: imported
  hours have estimated hour boundaries, weigh half when the next hour is missing, and
  count only where the heat signal itself has statistics (a `%` effort sensor, a power or
  energy sensor). With `hvac_action` as the only heat signal, history before the
  installation teaches nothing.
- **Rest of the house.** Neighbouring rooms are held at their current temperature in
  predictions; they usually heat and cool with the zone, so long predictions while the
  whole house cools are somewhat optimistic.
- **Sun and windows.** The solar term uses a clear-sky model and the weather entity's
  cloud coverage, not a measured irradiance: shading by buildings, trees or blinds is
  not known, and a zone without `cloud_coverage` history learns on the clear-sky index
  (it then also predicts with clear sky). When the forecast has no cloud coverage and
  the weather entity reported none in the last outdoor gap, predictions use clear sky,
  which overstates the sun on a cloudy day. The main window direction is a single facade;
  a corner room with two is best left unset.
- **Open windows without a sensor** are seen only as a fall: an opening while the
  heating is on and the room still warms, or a slow one (on a synthetic leaky room,
  falls under ~6 K/h with the heating off), is not detected; on the synthetic rooms
  about 84 % of 1–3 K openings are. The live state needs two 5-minute rows of fall, so
  `window_open` comes 10–15 minutes after the window opened (at once with a sensor).
  Before the first fit, the live state has only the 1.5 K/h floor: a room that cools
  faster than that can read as an open window for a while.
- **Stepped or coarse temperature sensors** report only changes: the fall between two
  reports is spread over the time since the previous one, so a single step after a
  plateau (0.6 K after 50 minutes is 0.7 K/h) stays under the 1.5 K/h floor and an
  opening seen only as that step is not detected.
- **A warm spike of the air alone** (a radiator's or a person's warm plume next to the
  sensor, a brief warm-up faster than the fitted heating rate) decays faster than the
  model explains: right after the heat stops such a decay can be marked as a short
  opening (30 minutes on one real room), and a slower decay of a few hours is not.
- **Detected openings are masked only in the 14-day fine record.** Once those hours move
  to the hourly archive only the hourly guard applies; on synthetic rooms `b_o` still
  stays within 2.5 % of the truth after 90 days.
- **Shade line in `auto` without a weather entity**, measured on synthetic profiles at
  35/45/55° N: a shaded sensor at 55° N in March with a 14 K daily range can be taken
  for one in the sun for a few days (its daytime readings are then capped, too cold); a
  sensor in the sun at 35° N in July reading only 5 K too high can be missed (left
  uncapped, too warm).
- **An outdoor sensor in the sun in `sensor` or `min` mode hides the solar gain**: the
  inflated outdoor already explains the warm days, so `s` is fitted at 0. Use `auto`
  (the repair suggests it).
- **The live open-window check** reads the outdoor of the last 3 hours with the archive
  hours as context, not the fit's fine record: in `auto` its outdoor can differ
  slightly from the fit's near a day boundary.
- The heating effort from `hvac_action` is on/off; a real valve-opening sensor gives more
  precise results.
- Without an outdoor source, preheat estimates fall back to a seasonal profile and cannot
  follow the weather.

## Troubleshooting and diagnostics

- Check the `reason` attribute of the preheat sensors (see above) to see why there is no
  value, and the `reliable` attribute of the parameter sensors.
- Download diagnostics from Settings → Devices & services → Heatcast → zone, or call
  `room_thermal_model.export_diagnostics`. With `anonymize: true` the file has no entity
  id, zone or friendly name and no location, and can be shared in an issue; anyone can
  then score v0.5 and v1 on it with
  `python -I scripts/replay/replay_eval.py <file>.json` (from a checkout of this
  repository).
- Changing the input sensors via **Reconfigure** keeps the stored data and the archive,
  drops only the learnt parameters and merges the recorder history of the new inputs over
  the stored data (the recorder wins where it has data); the next fit relearns the
  parameters. It does not re-import the statistics: older hours keep the outdoor and
  neighbour data of the previous sensors (daytime outdoor values of hours older than the
  recorder history are cleared after an outdoor change) until you call
  `room_thermal_model.backfill_statistics`, which rebuilds them from the new sensors'
  statistics.
- To relearn from scratch, call `room_thermal_model.retrain` with `replace: true`, or
  `room_thermal_model.reset`. `reset` also forgets the hourly archive; the long-term
  statistics back-fill then runs again at the next start (or call
  `room_thermal_model.backfill_statistics`).
- A diagnostics dump can be refit and scored offline with
  `python -I scripts/replay/replay_fit.py diag_zone.json`.

## Contributing and development

```bash
pip install -r requirements_test.txt
pytest                                  # pure model tests (no HA) + integration tests
ruff check . && ruff format --check .   # lint and formatting
python scripts/simulate.py --days 30    # synthetic rooms: learning curve
```

The model core (`rtm_core/`) is pure Python with numpy and no Home Assistant imports,
behind a `ThermalModel` interface, so it can be tested alone or replaced by another
backend.

Issues and pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and
the [Code of Conduct](CODE_OF_CONDUCT.md); questions and ideas go to
[Discussions](https://github.com/giogandola98/ha-heatcast/discussions), and security issues
are reported privately as described in [SECURITY.md](SECURITY.md). AI-assisted
contributions are welcome under the [AI policy](AI_POLICY.md).

## License

MIT, see [LICENSE](LICENSE).
