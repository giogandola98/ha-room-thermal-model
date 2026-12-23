# Changelog

All notable changes to Heatcast (formerly Room Thermal Model) are listed here. Releases
before 0.6.0 are described on the
[GitHub releases page](https://github.com/giogandola98/ha-heatcast/releases).

## 0.6.0b0 (beta)

A new model and a new storage format. The upgrade from 0.5 is automatic and keeps a
backup of the 0.5 data for 30 days of operation; see "Upgrade from 0.5" in the README for
what is migrated and how to go back.

### Added

- **Adaptive sensor staleness and partial neighbour mean**: the indoor and neighbour
  sensors count as current for 3 × their own reporting interval (bounded by the maximum
  sensor age); the neighbour mean uses the neighbours that are current, each corrected
  for its usual offset, live and in the statistics back-fill.
- **Hourly archive** of up to 730 days next to a 14-day, 5-minute record, so old seasons
  keep counting after the recorder has purged them.
- **Long-term statistics back-fill**: on the first setup and after the upgrade, the
  recorder's hourly statistics of the room, outdoor, neighbour and effort sensors fill the
  archive for up to 730 days. An imported hour never replaces one Heatcast observed itself.
- New service `room_thermal_model.backfill_statistics` (optional `days`, 1–730) to run the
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
- `numpy` is now a requirement (Home Assistant already ships it).

### Known limitations

- A `climate` entity is still required, floor heating is not configurable yet, and every
  neighbour sensor must have a value; these come with 1.0.
