# Upgrading to Roomcast 1.0

## From Room Thermal Model / Roomcast 0.x (domain `room_thermal_model`)

1.0 changes the integration domain from `room_thermal_model` to `roomcast`. There is no
intermediate release to install first.

1. Update Roomcast to 1.0 in HACS (it is the same repository,
   `giogandola98/ha-roomcast`; the old name *Room Thermal Model* redirects to it). 1.0
   installs into `custom_components/roomcast`.
2. Restart Home Assistant.
3. At the first start Roomcast imports every zone of the old integration. Check
   Settings → Devices & services → **Roomcast**: the zones are there with their old
   names. *Room Thermal Model* has no zones left.
4. If `custom_components/room_thermal_model` is still there, delete it and restart
   once more (the old code is no longer used).
5. Replace `room_thermal_model.<service>` with `roomcast.<service>` in your scripts and
   automations (`retrain`, `backfill_statistics`, `reset`, `export_diagnostics`).

What the import keeps, per zone:

- **Config entry**: title, inputs, options and unique id (an entry of 0.5 also gets the
  1.0 defaults: emitter type *radiator*, house scenario *auto*).
- **Entities**: the same entity ids, so the recorder history, the long-term statistics,
  dashboards, customisations and automations keep working. Their unique ids now start
  with the new entry id.
- **Device**: the same device (area, name and customisations kept), now belonging to
  Roomcast.
- **Learnt data**: the main store, the hourly archive and the 0.5 backup are copied to
  `.storage/roomcast.<new entry id>*`; the `room_thermal_model.*` files are then
  deleted.

The import runs once per zone and resumes at the next start if Home Assistant stopped in
the middle. If the old integration is still installed and its zones are loaded, they are
unloaded first; while one is still starting, the Roomcast zone retries a few seconds
later.

**When a zone is not imported:**

- *A Roomcast zone for the same room already exists* (you added it by hand): nothing is
  merged. Remove one of the two zones, then restart to import the old one, or keep the
  new zone and remove the old one.
- *The old zone was saved by a newer release* than this Roomcast: update Roomcast.

### Zones that were still on 0.5

A 0.5 zone is upgraded during the import exactly as an upgrade to 0.6 did:

- the 5-minute history of 0.5 (up to 30 days) becomes hourly archive rows, its last 14
  days stay as the fine 5-minute record, and the logged heat-ups carry over;
- the 0.5 parameters are mapped to the new model until the first refit, so the sensors
  do not go unknown;
- the recorder history is merged once, and the hourly long-term statistics of the room,
  outdoor, neighbour and effort sensors back-fill the archive for up to 730 days (only
  with a separate room temperature sensor: a climate entity has no statistics).

The untouched 0.5 data are kept in `.storage/roomcast.<entry_id>.v1_backup` for 30 days
of operation (720 successful hourly runs; time with Home Assistant switched off does not
count), then deleted.

## Going back

0.x cannot read the stores of 1.0 under the new names, and the old zones are removed by
the import. To go back to 0.x:

1. Before removing anything, copy the `.storage/roomcast.<entry_id>.v1_backup` files
   (they exist for 30 days of operation after a 0.5 zone was imported) somewhere safe.
2. Remove the Roomcast zones and Roomcast itself, install the old release and add the
   zones again. They learn afresh from the recorder history and the long-term
   statistics.
3. To give a re-added zone its 0.5 state back: stop Home Assistant, copy the saved
   backup over `.storage/room_thermal_model.<entry id of the re-added zone>`, start.

1.0 never overwrites a store written by a newer release: the setup fails with a repair
issue instead.
