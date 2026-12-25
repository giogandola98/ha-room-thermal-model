# How Roomcast models a room

This page describes the model behind Roomcast 1.0: the equations, how terms are selected
and scored, and what each status means. The README covers installation and the
entities.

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
  the time before Roomcast was installed, from the recorder's long-term statistics,
  which the recorder never purges. An imported hour never replaces one Roomcast observed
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

**Two coasting branches** (`rtm_core/hybrid.py`). Beside the zone model each zone keeps
the frozen 0.5.0 estimator (`rtm_core/legacy05`), fed the same samples on its own
5-minute grid of the last 30 days (one outdoor input: the sensor, else the weather
entity). It fits `dT/dt = a·u(t−d) − b·(T − T_env) + c` on every step, recency-weighted,
with `T_env = (1 − w)·T_out + w·T_nb` and a searched neighbour weight `w` (`w = 0`
without neighbours), and coasts as `T_eq + (T0 − T_eq)·e^(−b·t)`, `T_eq = T_env + c/b`,
the outdoor part averaged over the horizon and the neighbours held. Every 6 hours the
0.5 fit runs and `(data end, zone parameters, 0.5 parameters)` is logged (16 days kept).
The coasting hours of the ring (no heating row over the horizon, known temperature at
both ends) are then scored at 3, 6, 12 and 24 h with the newest logged entry whose data
ended by each origin, so both branches are scored out of sample on the same origins
(endpoint RMSE). Per horizon the branch with the lower error is used once `8·h` hourly
origins are scored (they overlap: about 8 independent cool-downs); a horizon with fewer
keeps the 0.5 branch. `coast` (and so the arrival temperature, and the "without
preheat" floor of `with_preheat_c`) follows the branch of the longest horizon at or
below the requested minutes; the 0.5 branch also answers when the zone model has no
reliable parameters. Heat-ups and the preheat start (one simulation of the cool-down and
the heat-up together) always use the zone model. The summary's `coasting` key holds
the 0.5 parameters, the choice and the scores.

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

## Statuses

`sensor.<zone>_model_status` is the one entity automations should gate on.

| Status | Meaning |
|---|---|
| `learning` | no usable parameters yet; the preheat uses the emitter type's prior |
| `provisional` | parameters exist, but from fewer than 5 heat-ups, or the predictions are not yet better than "the temperature stays the same" on held-out data |
| `ready` | at least 5 heat-ups and held-out predictions better than persistence |
| `stale` | no usable data for 7 days |
| `unreliable` | the plausibility check failed (see *Stability and plausibility* above) |
| `no_temperature` | the room temperature input is missing |
| `no_outdoor` | the outdoor input is missing |
| `window_open` | a window is open now (window sensor or detected); the preheat minutes keep their last value |
| `unheated` | a zone with the emitter type `unheated`: coast and arrival temperature only |

Gate your own automations on `ready` or `provisional`.
