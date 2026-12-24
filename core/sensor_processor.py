from math import isfinite


class SensorProcessor:
    """Convert raw sensor readings and environmental detections to estimates."""

    def __init__(self, beacon_range=18.0, threat_range=22.0):
        if (
            not isinstance(beacon_range, (int, float))
            or not isinstance(threat_range, (int, float))
            or not isfinite(beacon_range)
            or not isfinite(threat_range)
            or beacon_range <= 0
            or threat_range <= 0
        ):
            raise ValueError("Sensor ranges must be positive and finite")
        self.beacon_range = float(beacon_range)
        self.threat_range = float(threat_range)

    @staticmethod
    def _position(values):
        if len(values) != 3:
            raise ValueError("Expected a 3D position or direction")
        result = tuple(float(v) for v in values)
        if not all(isfinite(v) for v in result):
            raise ValueError("Values must be finite")
        return result

    @staticmethod
    def _clamp(value):
        value = float(value)
        if not isfinite(value):
            raise ValueError("Sensor confidence and strength must be finite")
        return max(0.0, min(1.0, value))

    @staticmethod
    def _estimate_position(origin, direction, distance):
        return tuple(origin[i] + direction[i] * distance for i in range(3))

    @staticmethod
    def _mapping(value):
        if isinstance(value, dict):
            return dict(value)
        return vars(value)

    @classmethod
    def _environment_hazards(cls, observation):
        """Return normalized hazard records without assuming SDK fields exist."""
        hazards = []
        for raw in getattr(observation, "nearby_hazards", ()) or ():
            item = cls._mapping(raw)
            if "position" not in item and "center" not in item:
                continue
            hazards.append(item)

        # Some SDKs report hazards inside nearby_obstacles with a type flag.
        for raw in getattr(observation, "nearby_obstacles", ()) or ():
            item = cls._mapping(raw)
            kind = str(item.get("kind", item.get("type", ""))).lower()
            if not (
                item.get("hazard") is True
                or item.get("is_hazard") is True
                or kind in {"hazard", "danger", "danger_zone"}
            ):
                continue
            if "center" in item or "position" in item:
                hazards.append(item)
        return hazards

    def process(self, observation):
        """Return beacon/threat estimates plus observed hazard geometry.

        Beacon and threat distance estimation follows the SDK demo signal
        model. Hazard records are passed through as geometry; the knowledge
        base validates and stores them for safety checks.
        """
        origin = self._position(observation.own_position)
        beacon_estimates = []

        for reading in getattr(observation, "sensor_readings", ()) or ():
            direction = self._position(reading.estimated_direction)
            strength = self._clamp(reading.signal_strength)
            confidence = self._clamp(reading.confidence)
            estimated_distance = (1.0 - strength) * self.beacon_range
            beacon_estimates.append({
                "position": self._estimate_position(origin, direction, estimated_distance),
                "direction": direction,
                "strength": strength,
                "confidence": confidence,
                "attraction": strength * confidence,
                "timestamp": reading.timestamp,
            })

        threat_estimates = []
        for signal in getattr(observation, "threat_signals", ()) or ():
            direction = self._position(signal.estimated_direction)
            strength = self._clamp(signal.signal_strength)
            confidence = self._clamp(signal.confidence)
            estimated_distance = (1.0 - strength) * self.threat_range
            threat_estimates.append({
                "position": self._estimate_position(origin, direction, estimated_distance),
                "direction": direction,
                "strength": strength,
                "confidence": confidence,
                "risk": strength * confidence,
                "timestamp": signal.timestamp,
            })

        return {
            "agent_position": origin,
            "beacons": beacon_estimates,
            "threats": threat_estimates,
            "hazards": self._environment_hazards(observation),
        }