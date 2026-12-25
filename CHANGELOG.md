# Changelog

All notable changes to Roomcast (formerly Room Thermal Model) are listed here. Releases
before 0.6.0 are described on the
[GitHub releases page](https://github.com/giogandola98/ha-roomcast/releases).

## 1.0.0

### Added

- **Two branches for the cool-down forecast.** Heat-ups and the preheat start use the
  1.0 model; the coast (and so the arrival temperature) can also use the 0.5 estimator,
  which each zone now keeps beside it, fed the same samples (its 30 days of 5-minute
  data add about 200 kB to the zone's stored state). Every 6 hours both are
  scored on the cool-downs after their previous fits, at 3, 6, 12 and 24 h, and each
  horizon uses the better one; a horizon not scored enough yet (a new zone, the first
  days after the upgrade) keeps the 0.5 estimate. Works with any number of zones, with
  or without neighbours. Diagnostics key `coasting`.
- **House scenarios.** Zones whose room sensors are each other's neighbours find each
  other (siblings), and a zone learns a small model of the rest of the house from its
  heated siblings' hourly heating. It is used only for the horizons (3, 6, 12, 24 h)
  where it beats holding the neighbours at their current temperature on the zone's past
  data. The *house scenario* option now applies: `together` (the siblings pre-heat too),
  `alone`, or `auto` (`together` when a heated sibling shares the arrival sensor).
- `sensor.<zone>_arrival_temperature` attributes `low_c` / `high_c` (an 80 % band that
  widens with the time to the arrival), `with_preheat_c` (the temperature the planned
  preheat gives at the arrival) and `low_confidence` (arrival more than 24 h ahead).
- **Outdoor mode `auto` works** (it read like `sensor` in 0.6.0b0). With a weather entity
  the outdoor temperature is the weather entity's plus the mean difference to the
  outdoor sensor at night (the last 7 days, sun below −3°): the forecast source
  calibrated on the local sensor, so sun on the sensor no longer shortens the learnt
  time constant. The weather forecast gets the same offset. A week without nights with
  both values keeps the last offset.
- Without a weather entity, `auto` caps the sensor's daytime readings by its *shade line*
  + 1 K, but only once the sensor is found in the sun: on at least 3 of the last 14 days
  its excess over the line from its sunrise to its sunset reading peaked within 1.5 h of
  solar noon and, before noon and normalised by the sun's height (÷ sin elevation),
  exceeded 9 K. The air's own afternoon warming does not count (a shaded sensor's
  excess peaks later and stays small before noon), so a shaded sensor is left as it is.
  Before today's sunset reading the line follows the mean sunrise→sunset slope of the
  sunny days of the last week (no such day: no cap).
- Repair `outdoor_sun_exposure` (informational, with hysteresis): raised when the
  outdoor sensor is found in the sun (more than 3 K above the weather on 3 of the last 14
  days, or the shade-line rule above), cleared once its sun excess has stayed below 2 K
  for 3 days in a row; an ignored issue stays ignored until then. It shows the measured
  excess. In `auto` nothing needs doing; in another mode it suggests `auto`.
- `sensor.<zone>_outdoor_used` attributes `offset_k`, `sun_excess_k` and `sun_exposed`.
- **Solar gain term.** A sun index (clear-sky irradiance from the sun's height × a cloud
  factor from the weather entity's `cloud_coverage`, × the facade share when the main
  window direction is set) is offered to model selection as the term `solar` and kept
  only when it lowers the cross-validated 3-hour forecast error by 3 %. When kept, the
  pre-heat, coast and preheat start use the forecast's cloud coverage, once most of the
  (recency-weighted) archive carries cloud coverage: until then `s` was fitted mostly on
  the clear-sky index, and predictions stay clear-sky too. The term is decided once a
  day (the decision survives restarts): between two checks a rejected term is not tried
  and a selected one is kept without re-scoring the set without it, so an hourly refit
  costs about the same as before (the daily check itself costs ~75 ms more on a zone
  where the term is selected, ~3 ms per hour amortised). On a synthetic sunny room the
  6-hour daytime forecast error falls by ~85–90 %.
- The main window direction (already asked in the surroundings step) is now used, and
  is also an option. Changing it keeps the data and refits the parameters. A zone that
  already had a direction set (0.6.0b0) keeps its parameters on upgrade.
- The fine record and the hourly archive keep the weather entity's cloud coverage
  (new columns, written only when there is a value). A new zone also takes it from the
  recorder history of the weather entity; existing zones collect it from now on (no
  re-import).
- **Open windows.** The window sensors (asked in the surroundings step, stored since
  0.6.0b0) are now read, live and from the recorder history: while one reports open
  (`on`, or `open`), the rows are flagged and left out of learning. With or without a
  sensor (another window, a contact that missed it), a fall faster than `max(1.5 K/h, 4
  × the modelled loss)` for 10 minutes marks an opening until the slope is back within
  twice the modelled one, at most an hour at a time; the modelled loss includes the heat
  (a fall while heating counts in full, a throttling valve's heat does not), and right
  after the heat stops the threshold is raised by the heating rate × the heat that just
  stopped (a convector zone also needs 15 minutes of fall), so a normal switch-off is
  not an opening. While a window is open now the status is `window_open` and
  `preheat_minutes` keeps its last value. On synthetic rooms with unflagged 1–3 K
  openings twice a week, about 84 % are masked and `b_o` stays within 3 % of the truth;
  rooms without openings have almost no row masked. The first fit masks with provisional
  parameters (the base model fitted once on the same rows).
- **Diagnostics for v1.** The download and the `export_diagnostics` file now carry the
  model's structure (lag, terms, parameters), the rejected terms with their gain, the
  held-out rolling-origin scores, an episode-log summary (calibration, p80 coverage,
  logged predicted − actual minutes), the archive coverage (hours, back-filled hours,
  hours per month, share of hours with each input), the companion node, the last solar
  check, a summary of the open-window mask, and the hourly archive itself (a zone with
  two years of archive: about 1 MB of data, 2.5 MB as the indented file). `export_diagnostics` has a new field
  `anonymize`: entity ids become `<domain>.entity_<n>`, the zone, friendly and home names
  are replaced and the location (and the archive's solar column) is left out; the learnt
  data stays, so the file can be shared.
- `scripts/replay/replay_eval.py <diagnostics.json>` prints, for each zone of a download
  or an export (anonymised or not), the spec's metrics for v0.5 and v1 side by side on
  the stored data: heat-up error (rolling origin and block CV) next to the naive
  median-heating-rate baseline, coasting RMSE at 3/6/12/24 h next to persistence, p80 /
  p90 coverage and the logged start-time error, parameter stability, fit time and stored
  size. Both versions are trained only on the data before each scored heat-up.

### Changed

- **The integration domain is now `roomcast`** (was `room_thermal_model`). After the
  update and a restart, Add integration → Roomcast offers *Import my Room Thermal Model
  zones* (Home Assistant does not load a custom integration before it has a zone, so the
  import cannot start by itself; with `roomcast:` in YAML, or once any Roomcast zone
  exists, it also runs at the start). Every zone of the old integration is imported:
  same title, inputs, options, entity ids, device and learnt data (main store, hourly
  archive, 0.5 backup); the old entries and their store files are removed. An interrupted import resumes at the next
  start. Services are now `roomcast.*`. See [docs/UPGRADE.md](docs/UPGRADE.md).
- The model description moved from the README to [docs/MODEL.md](docs/MODEL.md); the
  README has a table of supported setups and a FAQ.

- `binary_sensor.<zone>_window_suspected` (diagnostic) is now the live state: on while a
  window is open now (a window sensor, or an opening detected on the newest rows), the
  same condition as the status `window_open`. It was the last fit's guess for the newest
  hour. The fit's guard it replaces (a fall of 0.6 K in 15 minutes beyond the room's own
  99th percentile, held 2 hours) is gone; the hourly guard on archive hours is
  unchanged. The detector uses the published parameters, so a refit right after another
  one can mask a few rows differently (a refit on the same data settles after one or
  two).
- Store: each pending sample carries the weather value, the cloud coverage and the
  window state as its 8th to 10th elements (0.6.0b0 reads the first seven); the fine
  record's window flags were already stored.
- Zones set up with 0.6.0b0 in `auto` (the default for new zones there) change on
  upgrade: their outdoor temperature becomes the calibrated weather (or the capped
  sensor), so their heat-up minutes, coasts and parameters move, most where the sensor
  gets sun. `sensor.<zone>_outdoor_used` shows that value, and the forecast used by
  the pre-heat carries the night offset.
- The stored outdoor columns are the raw outdoor sensor and the raw weather value side
  by side (the weather column was empty before); the outdoor mode is applied when the
  model reads them. Changing the outdoor mode or the outdoor sources no longer clears
  the daytime outdoor values of data older than the recorder history: everything is
  kept and the parameters are refitted. Rows written before the upgrade hold, in the
  sensor column, the combined value of the mode then in use (their weather column is
  empty): a mode change does not reconvert them, and every mode reads them as they are,
  except that in `auto` the shade cap also applies to them on the days the sensor is
  found in the sun.
- Zones in `sensor`, `weather` or `min` (every zone set up before 0.6) read the same
  outdoor temperature as before, with two small exceptions. When the outdoor sensor is
  unavailable, its last value is carried for up to 3 hours (as for a missing sample)
  before the weather takes over, where the weather took over at once before. In `min`,
  the hours older than 14 days compare the hourly means of the two sources instead of
  averaging the lower of the two per 5 minutes: they differ only in hours where the two
  cross, by a few tenths of a kelvin. Stored data keeps its meaning, so there is no
  re-import and no extra refit on upgrade. A zone in `min` because its sensor gets sun
  may switch to `auto`.
- A downgrade to 0.6.0b0 keeps working: this version only adds store keys (the outdoor
  calibration, the solar check, the learnt window direction, three values per pending
  sample, the cloud columns). But 0.6.0b0 reads the raw sensor where it stored the
  combined value, in every row this version wrote (the 14-day ring and the hourly
  archive). For a zone in `weather` or `min` whose sensor gets sun that is as if it were
  in `sensor`: on a sunny synthetic room the outdoor loss falls by about 55 % (a shaded
  sensor: about 1 %). After such a downgrade run the `retrain` service with `replace` to
  rebuild from the recorder history (older data is then lost).
- The `scenario` attribute of `sensor.<zone>_preheat_minutes` is the scenario actually
  simulated: `together` or `alone` once the house model is validated, `frozen`
  otherwise (it was always `frozen` before). Without a validated house model the
  heat-up minutes, leads and coasts are those of 0.6.0b0, with one exception: a target
  the simulation reaches within 48 h is no longer reported `unreachable` because the
  steady state at full heat (`max_reachable_temperature`) lies just below it. With the
  house model on, `max_reachable_temperature` is the steady state of the coupled house
  under the scenario.
- Zones whose `solar` term is not selected publish the same values as before; the fit
  diagnostics list the term's gain under `selection`, and with a home location `solar`
  no longer appears in `dropped_inputs` (the sun index is always available: it is
  offered, not dropped). Where it is selected, the
  parameters (`c` most), heat-up minutes and coasts change by day.
- A downgrade to 0.6.0b0 drops the cloud columns at its next save (it ignores them, and
  the `solar` term) and fits as before.
- `together` assumes the siblings heat at their share of heating over the last 14 days;
  when they did not heat at all (heating off, summer) that share is unknown and the
  heat-up is never shorter than with frozen neighbours. A sibling whose heating is
  switched off does not count for `auto`.

## 0.6.0b0 (beta)

A new model and a new storage format. The upgrade from 0.5 is automatic and keeps a
backup of the 0.5 data for 30 days of operation; see "Upgrade from 0.5" in the README for
what is migrated and how to go back.

### Added

- **Three-step config flow** (room → heating signal → surroundings) with an **emitter
  type** (radiator, convector, floor, unheated). The **climate entity is optional**: a
  zone needs a room sensor or a climate, and a heated zone without a climate uses its
  heat source as the signal. An `unheated` zone skips the heating step and never
  predicts a preheat (status `unheated`). Two zones may not share a room sensor or a
  thermostat. Reconfigure runs the same steps and keeps the stored data.
- **Heat-signal adapters** in use: Versatile Thermostat power percentages (over_switch:
  `on_percent`; over_valve: the valve opening; over_climate with valve regulation: its
  power percentage; a plain over_climate keeps `hvac_action`), a heating
  demand sensor, a heat-source power sensor (scaled by its running 95th percentile,
  kept across restarts), a heat source alone. The adapter is chosen once per zone, when
  the climate is first available, and the history import uses the same one.
- New inputs: heat source power sensor, window sensors, main window direction (the last
  two stored for later releases). New options: house scenario, archive retention
  (90–730 days). The outdoor mode `auto` is the default for new zones (for now it reads
  like `sensor`); existing zones keep theirs.
- Upgrade: the recorder history is merged once more through the zone's adapter (for a
  Versatile Thermostat its power percentage replaces the on/off `hvac_action`), then the
  parameters are refitted once without the 20 %/day limit; the latch and the maturity
  evidence stay. Hours older than the recorder retention keep their previous on/off
  effort.
- Floor heating: the floor emitter-lag grid and a longest preheat of 720 min by default.
  Left at its default, the longest preheat follows the emitter type.
- `scripts/check_translations.py` (run in CI): identical keys and placeholders in
  `strings.json` and the en/it/fr/de translations.

- **Adaptive sensor staleness and partial neighbour mean**: the indoor and neighbour
  sensors count as current for the larger of 3 × the 90th percentile and 1.5 × the
  longest of their last 50 reporting gaps (at least 30 min, never above the maximum sensor
  age, which stays the limit until enough gaps are known); the learnt gaps are kept
  across restarts; the neighbour mean uses the neighbours that are current, each corrected
  for its usual offset, live and in the statistics back-fill.
- **Hourly archive** of up to 730 days next to a 14-day, 5-minute record, so old seasons
  keep counting after the recorder has purged them.
- **Long-term statistics back-fill**: on the first setup and after the upgrade, the
  recorder's hourly statistics of the room, outdoor, neighbour and effort sensors fill
  the archive for up to 730 days. An imported hour never replaces one Roomcast observed
  itself.
- New service `roomcast.backfill_statistics` (optional `days`, 1–730) to run the
  import again, e.g. after changing the outdoor or neighbour sensors. `retrain` now also
  runs it.
- **Emitter lag**: the radiator's warm-up and afterglow (time constant and dead time) are
  learnt from the 3-hour forecast error instead of a pure dead time.
- **Longest preheat** option (`max_preheat_minutes`, 360 min by default, 60–2880) and
  the status `beyond_horizon`: a slow room whose heat-up needs more than the option starts
  that long before the arrival and still shows its computed minutes (attribute `capped`),
  instead of never pre-heating as `unreachable`. Predictions simulate up to 48 hours.
- **Downgrade guard**: data written by a newer release make the setup fail with a repair
  issue instead of being overwritten.
- **Model status sensor** `sensor.<zone>_model_status` (enum: `learning`, `provisional`,
  `ready`, `stale`, `unreliable`, `no_temperature`, `no_outdoor`, `window_open`): the one
  entity to gate automations on, with the reasons it is not ready (`reasons`,
  `missing_inputs`, `preheat_reason`).
- `sensor.<zone>_preheat_minutes` gains `minutes_p90`, `scenario`, `minutes_alone`,
  `minutes_together` and `confidence`; the time constant and the dead time gain
  `emitter_lag_minutes`.
- Two diagnostics, disabled by default: `sensor.<zone>_outdoor_used` (the outdoor value
  used, with the raw sensor and weather values) and
  `binary_sensor.<zone>_window_suspected`.
- **Repairs**: *input missing* (one per input entity deleted or renamed; the zone keeps
  working with the others, nothing is reported while Home Assistant starts) and *heat
  signal never on* (14 days with at least 12 cold days and no heating seen; never for
  unheated zones, in summer, while the thermostat is off or when its effort is only
  inferred).

### Changed

- The fit is an integral heat balance over 1-hour windows solved by non-negative least
  squares (numpy; under a second, in the background), with forward selection of the
  neighbour and cold-weather terms, plausibility checks and at most 20 % parameter change
  per day once the model is ready.
- Predictions come from one forward simulation (preheat minutes, coast, preheat start);
  the closed-form formulas are gone. Model work runs in the executor.
- The heat-up correction no longer waits for 5 heat-ups: a neutral prior worth 5 heat-ups
  is pooled with the logged ones.
- Maturity and the held-out errors are computed by rolling origin over the archive.
- Store format 2.1 for the zone data plus a separate archive store; config entries move to
  1.2 (new settings `emitter_type` = radiator and `house_scenario` = auto by default).
  Entity ids, unique ids and the `preheat_now` latch are unchanged.
- An `unheated` zone has only the arrival temperature, the time constant, the model
  status and the maturity; its other entities are removed from the entity registry. No
  entity of a heated zone is renamed or removed.
- `numpy` is now a requirement (Home Assistant already ships it).

### Known limitations

- An `unheated` zone has no heating contrast, so its parameters (and its arrival
  temperature) wait for the neighbour coupling of a later release.
