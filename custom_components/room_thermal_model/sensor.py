"""Sensor platform."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from homeassistant.components.sensor import (
    DOMAIN as SENSOR_DOMAIN,
)
from homeassistant.components.sensor import (
    ENTITY_ID_FORMAT,
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.const import PERCENTAGE, EntityCategory, UnitOfTemperature, UnitOfTime
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import (
    KEY_ARRIVAL_TEMPERATURE,
    KEY_DEAD_TIME,
    KEY_HEATING_RATE,
    KEY_HOLD_COST,
    KEY_MAX_REACHABLE,
    KEY_MODEL_MATURITY,
    KEY_MODEL_STATUS,
    KEY_OUTDOOR_USED,
    KEY_PREHEAT_MINUTES,
    KEY_PREHEAT_START,
    KEY_TIME_CONSTANT,
)
from .coordinator import RTMConfigEntry, RTMCoordinator
from .entity import RTMEntity, async_drop_unheated_entities
from .rtm_core.evaluate import Status

PARALLEL_UPDATES = 0

UNIT_KELVIN_PER_HOUR = "K/h"


def _round(value: float | None, digits: int = 2) -> float | None:
    return round(value, digits) if value is not None else None


async def async_setup_entry(
    hass: HomeAssistant,
    entry: RTMConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up sensors (spec §3.7: an unheated zone only coasts, so it has the arrival
    temperature, the time constant, the status and the maturity only)."""
    coordinator = entry.runtime_data
    arrival = bool(coordinator.inputs.arrival_sensor)
    entities: list[SensorEntity]
    if coordinator.inputs.unheated:
        async_drop_unheated_entities(hass, entry, SENSOR_DOMAIN)
        entities = [
            ModelMaturitySensor(coordinator),
            TimeConstantSensor(coordinator),
            ModelStatusSensor(coordinator),
        ]
        if arrival:
            entities.append(ArrivalTemperatureSensor(coordinator))
        async_add_entities(entities)
        return
    entities = [
        PreheatMinutesSensor(coordinator),
        MaxReachableSensor(coordinator),
        ModelMaturitySensor(coordinator),
        TimeConstantSensor(coordinator),
        HeatingRateSensor(coordinator),
        DeadTimeSensor(coordinator),
        HoldCostSensor(coordinator),
        ModelStatusSensor(coordinator),
        OutdoorUsedSensor(coordinator),
    ]
    if arrival:
        entities.append(PreheatStartSensor(coordinator))
        entities.append(ArrivalTemperatureSensor(coordinator))
    async_add_entities(entities)


class RTMSensor(RTMEntity, SensorEntity):
    """Base zone sensor."""

    _key_name: str

    def __init__(self, coordinator: RTMCoordinator) -> None:
        """Initialize the sensor."""
        super().__init__(coordinator, self._key_name, ENTITY_ID_FORMAT)


class PreheatMinutesSensor(RTMSensor):
    """Minutes of full heating needed to reach the target (unknown while learning)."""

    _key_name = KEY_PREHEAT_MINUTES
    _attr_native_unit_of_measurement = UnitOfTime.MINUTES
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 0

    @property
    def native_value(self) -> float | None:
        """Minutes (None when learning, unreachable or no temperature)."""
        zone = self.zone
        if zone is None or zone.preheat_minutes is None:
            return None
        return round(max(0.0, zone.preheat_minutes), 1)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Inputs and explanation of the estimate."""
        zone = self.zone
        if zone is None:
            return {}
        estimate = zone.preheat
        return {
            "target_c": _round(zone.target_c),
            "target_source": zone.target_source,
            "reachable": estimate.reachable if estimate else None,
            "start_c": _round(estimate.start_c if estimate else zone.indoor_c),
            "outdoor_used_c": _round(estimate.outdoor_used_c if estimate else zone.outdoor_c),
            "max_reachable_c": _round(estimate.max_reachable_c if estimate else None),
            "forecast_used": zone.forecast_used,
            "maturity": round(zone.quality.maturity * 100, 1),
            "reason": zone.status,
            "details": dict(estimate.reason) if estimate else {},
            "arrival": zone.arrival.isoformat() if zone.arrival else None,
            "coast_c": _round(zone.coast_c),
            "minutes_p50": _round(estimate.minutes_p50 if estimate else None, 1),
            "minutes_p80": _round(estimate.minutes_p80 if estimate else None, 1),
            "minutes_p90": _round(estimate.minutes_p90 if estimate else None, 1),
            "scenario": estimate.scenario if estimate else None,
            "minutes_alone": _round(estimate.minutes_alone if estimate else None, 1),
            "minutes_together": _round(estimate.minutes_together if estimate else None, 1),
            "confidence": estimate.confidence if estimate else None,
            "minutes_full_power": _round(estimate.minutes_full_power if estimate else None, 1),
            "capped": bool(estimate.reason.get("capped")) if estimate else None,
            "band_correction_minutes": (
                _round(estimate.minutes_p50 - estimate.minutes_full_power, 1)
                if estimate
                and estimate.minutes_p50 is not None
                and estimate.minutes_full_power is not None
                else None
            ),
        }


class PreheatStartSensor(RTMSensor):
    """When heating must start to reach the target at the arrival."""

    _key_name = KEY_PREHEAT_START
    _attr_device_class = SensorDeviceClass.TIMESTAMP

    @property
    def native_value(self) -> datetime | None:
        """Arrival minus preheat minutes (unknown without a future arrival or estimate)."""
        zone = self.zone
        return zone.preheat_start if zone else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Arrival used."""
        zone = self.zone
        if zone is None:
            return {}
        return {
            "arrival": zone.arrival.isoformat() if zone.arrival else None,
            "reason": zone.status,
        }


class ArrivalTemperatureSensor(RTMSensor):
    """Room temperature at the arrival without preheating (not below a setback setpoint),
    with its band and the temperature the planned pre-heat gives."""

    _key_name = KEY_ARRIVAL_TEMPERATURE
    _attr_device_class = SensorDeviceClass.TEMPERATURE
    _attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 1

    @property
    def native_value(self) -> float | None:
        """Coasted temperature at the arrival (unknown without arrival or reliable model)."""
        zone = self.zone
        return _round(zone.coast_c) if zone else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Arrival and setback floor used."""
        zone = self.zone
        if zone is None:
            return {}
        return {
            "arrival": zone.arrival.isoformat() if zone.arrival else None,
            "floor_c": _round(zone.floor_c),
            "target_c": _round(zone.target_c),
            # Task 6.3 (spec §3.3/§3.7): the p10–p90 band (widening with the time to the
            # arrival), the temperature with the planned pre-heat, and an arrival more
            # than 24 h ahead (the part of the prediction with the least evidence)
            "low_c": _round(zone.coast_low_c),
            "high_c": _round(zone.coast_high_c),
            "with_preheat_c": _round(zone.with_preheat_c),
            "low_confidence": zone.low_confidence,
        }


class MaxReachableSensor(RTMSensor):
    """Equilibrium temperature at full heating effort."""

    _key_name = KEY_MAX_REACHABLE
    _attr_device_class = SensorDeviceClass.TEMPERATURE
    _attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 1

    @property
    def native_value(self) -> float | None:
        """T_infinity (unknown before the first fit)."""
        zone = self.zone
        if zone is None or zone.preheat is None:
            return None
        return _round(zone.preheat.max_reachable_c)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Reliability of the model (unknown value when unreliable)."""
        zone = self.zone
        if zone is None or zone.parameters is None:
            return {}
        return {"reliable": zone.parameters.reliable}


class ModelStatusSensor(RTMSensor):
    """The single thing automations should gate on (spec §3.6): ``ready`` /
    ``provisional`` / ``learning`` and the reasons it is not ready."""

    _key_name = KEY_MODEL_STATUS
    _attr_device_class = SensorDeviceClass.ENUM
    _attr_options = [str(s) for s in Status]

    @property
    def native_value(self) -> str | None:
        """One of the eight statuses."""
        zone = self.zone
        return zone.model_status if zone else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Why: limits of the parameters, inputs gone, the heat signal check, and the
        preheat reason (``reason`` of the preheat sensors: ok, unreachable, ...)."""
        zone = self.zone
        if zone is None:
            return {}
        check = zone.heat_signal or {}
        return {
            "reasons": list(zone.status_reasons),
            "missing_inputs": list(zone.missing_inputs),
            "preheat_reason": zone.status,
            "heat_signal_never_on": bool(check.get("never_on")),
            "heat_signal_cold_days": check.get("cold_days"),
            "maturity": round(zone.quality.maturity * 100, 1),
        }


class OutdoorUsedSensor(RTMSensor):
    """Diagnostic: the outdoor temperature the model uses and its sources."""

    _key_name = KEY_OUTDOOR_USED
    _attr_device_class = SensorDeviceClass.TEMPERATURE
    _attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 1
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_entity_registry_enabled_default = False

    @property
    def native_value(self) -> float | None:
        """Outdoor temperature used now (by the outdoor mode)."""
        zone = self.zone
        return _round(zone.outdoor_c) if zone else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """The raw sensor and the weather, and the outdoor calibration (spec §3.5): the
        night offset sensor − weather, the sun excess of the sensor and whether it is
        exposed (empty until measured, and without an outdoor sensor)."""
        zone = self.zone
        if zone is None:
            return {}
        return {
            "sensor_c": _round(zone.outdoor_sensor_c),
            "weather_c": _round(zone.outdoor_weather_c),
            "outdoor_mode": self.coordinator.inputs.outdoor_mode,
            "offset_k": _round(zone.outdoor_offset_k),
            "sun_excess_k": _round(zone.sun_excess_k),
            "sun_exposed": zone.sun_exposed,
        }


class ModelMaturitySensor(RTMSensor):
    """How well the model knows the zone."""

    _key_name = KEY_MODEL_MATURITY
    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 0

    @property
    def native_value(self) -> float | None:
        """Maturity in percent."""
        zone = self.zone
        return round(zone.quality.maturity * 100, 1) if zone else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Quality report."""
        zone = self.zone
        if zone is None:
            return {}
        quality = zone.quality
        return {
            "samples": quality.samples,
            "heating_hours": _round(quality.heating_hours, 1),
            "cooling_hours": _round(quality.cooling_hours, 1),
            "rmse_c": _round(quality.rmse_c, 3),
            "baseline_rmse_c": _round(quality.baseline_rmse_c, 3),
            "rmse_4h_c": _round(quality.rmse_4h_c, 3),
            "baseline_rmse_4h_c": _round(quality.baseline_rmse_4h_c, 3),
            "duration_mae_minutes": _round(quality.duration_mae_minutes, 1),
            "episodes": quality.episodes,
            "episode_bias_minutes": _round(quality.episode_bias_minutes, 1),
            "p80_coverage": _round(quality.p80_coverage, 2),
            "last_fit": zone.last_fit.isoformat() if zone.last_fit else None,
            "bootstrapping": self.coordinator.bootstrapping,
        }


class HoldCostSensor(RTMSensor):
    """Temperature the zone loses per hour at the target: the cost of keeping it warm."""

    _key_name = KEY_HOLD_COST
    _attr_native_unit_of_measurement = UNIT_KELVIN_PER_HOUR
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 2

    @property
    def native_value(self) -> float | None:
        """K/h lost at the target at the current outdoor temperature (unknown if unusable)."""
        zone = self.zone
        if zone is None or zone.hold_cost is None:
            return None
        return _round(zone.hold_cost[0], 3)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Share of the full heating power needed to hold the target."""
        zone = self.zone
        if zone is None or zone.hold_cost is None:
            return {}
        return {"duty_percent": round(zone.hold_cost[1] * 100, 1), "target_c": zone.target_c}


class RTMParameterSensor(RTMSensor):
    """Diagnostic sensor exposing one learnt parameter."""

    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_state_class = SensorStateClass.MEASUREMENT

    def _value(self) -> float | None:
        raise NotImplementedError

    def _raw(self) -> float | None:
        zone = self.zone
        if zone is None or zone.parameters is None:
            return None
        value = self._value()
        return _round(value) if value is not None and value != float("inf") else None

    @property
    def native_value(self) -> float | None:
        """Unknown before the first fit and while the model is unreliable."""
        zone = self.zone
        if zone is None or zone.parameters is None or not zone.parameters.reliable:
            return None
        return self._raw()

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Reliability and, when unreliable, the raw learnt value (diagnostics)."""
        zone = self.zone
        if zone is None or zone.parameters is None:
            return {}
        attrs: dict[str, Any] = {"reliable": zone.parameters.reliable}
        if not zone.parameters.reliable:
            attrs["raw_value"] = self._raw()
        return attrs

    def _emitter_lag(self) -> dict[str, Any]:
        zone = self.zone
        if zone is None or zone.parameters is None:
            return {}
        return {"emitter_lag_minutes": _round(zone.parameters.emitter_lag_minutes, 0)}


class TimeConstantSensor(RTMParameterSensor):
    """Time constant tau = 1/b."""

    _key_name = KEY_TIME_CONSTANT
    _attr_native_unit_of_measurement = UnitOfTime.HOURS
    _attr_suggested_display_precision = 1

    def _value(self) -> float | None:
        assert self.zone is not None and self.zone.parameters is not None
        return self.zone.parameters.time_constant_hours

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Plus the coupling with the neighbouring rooms, when learnt."""
        attrs = super().extra_state_attributes
        zone = self.zone
        if zone is None or zone.parameters is None:
            return attrs
        p = zone.parameters
        attrs |= self._emitter_lag()
        if p.neighbor_weight > 0.0:
            attrs["neighbor_weight"] = _round(p.neighbor_weight)
            loss_out = p.loss_rate_per_h * (1.0 - p.neighbor_weight)
            attrs["outdoor_time_constant_hours"] = _round(1.0 / loss_out) if loss_out > 0 else None
            attrs["neighbor_time_constant_hours"] = _round(
                1.0 / (p.loss_rate_per_h * p.neighbor_weight)
            )
        return attrs


class HeatingRateSensor(RTMParameterSensor):
    """Heating gain a (K/h at full effort)."""

    _key_name = KEY_HEATING_RATE
    _attr_native_unit_of_measurement = UNIT_KELVIN_PER_HOUR
    _attr_suggested_display_precision = 2

    def _value(self) -> float | None:
        assert self.zone is not None and self.zone.parameters is not None
        return self.zone.parameters.heating_rate_k_per_h


class DeadTimeSensor(RTMParameterSensor):
    """Dead time d (radiator and valve lag)."""

    _key_name = KEY_DEAD_TIME
    _attr_native_unit_of_measurement = UnitOfTime.MINUTES
    _attr_suggested_display_precision = 0

    def _value(self) -> float | None:
        assert self.zone is not None and self.zone.parameters is not None
        return self.zone.parameters.dead_time_minutes

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Plus the emitter lag (the time constant of the emitter, spec §3.7)."""
        return super().extra_state_attributes | self._emitter_lag()
