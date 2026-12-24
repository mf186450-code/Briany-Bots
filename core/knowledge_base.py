from collections import defaultdict, deque
from math import floor, isfinite, sqrt


class KnowledgeBase:
    """Shared exploration memory, obstacle tracking and target estimation."""

    def __init__(
        self,
        cell_size=2.5,
        max_sensor_history=100,
        track_association_distance=5.0,
        max_track_age=30,
        movement_threshold=2.5,
    ):
        if not isinstance(cell_size, (int, float)):
            raise TypeError("cell_size must be numeric")
        if not isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be positive and finite")
        if not isinstance(max_sensor_history, int) or max_sensor_history <= 0:
            raise ValueError("max_sensor_history must be a positive integer")

        for name, value in (
            ("track_association_distance", track_association_distance),
            ("max_track_age", max_track_age),
            ("movement_threshold", movement_threshold),
        ):
            if (
                not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")

        self.cell_size = float(cell_size)
        self.max_sensor_history = max_sensor_history
        self.track_association_distance = float(track_association_distance)
        self.max_track_age = float(max_track_age)
        self.movement_threshold = float(movement_threshold)

        self.visited_cells = set()
        self.agent_positions = {}

        self.obstacles = {}
        self.restricted_zones = {}
        self.hazards = {}

        self.sensor_history = defaultdict(list)
        self.threat_history = []

        self.target_estimates = {}
        self.next_track_id = 1
        self.last_timestamps = {}

    @staticmethod
    def validate_position(position):
        if len(position) != 3:
            raise ValueError("Position must contain three coordinates")

        result = tuple(float(value) for value in position)

        if not all(isfinite(value) for value in result):
            raise ValueError("Coordinates must be finite")

        return result

    @staticmethod
    def _validate_confidence(confidence):
        confidence = float(confidence)
        if not isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")
        return confidence

    @staticmethod
    def _distance(first, second):
        return sqrt(sum(
            (first[i] - second[i]) ** 2
            for i in range(3)
        ))

    def cell_key(self, position):
        position = self.validate_position(position)
        return tuple(
            floor(value / self.cell_size)
            for value in position
        )

    def record_visit(self, agent_id, position, timestamp):
        if not agent_id:
            raise ValueError("Agent ID cannot be empty")

        position = self.validate_position(position)

        self.visited_cells.add(self.cell_key(position))
        self.agent_positions[agent_id] = position
        self.last_timestamps[agent_id] = timestamp

        return self.cell_key(position)

    def has_visited(self, position):
        return self.cell_key(position) in self.visited_cells

    @staticmethod
    def _is_restricted(obstacle):
        kind = str(
            obstacle.get("kind", obstacle.get("type", ""))
        ).lower()

        return (
            obstacle.get("restricted") is True
            or obstacle.get("is_restricted") is True
            or kind in {"restricted", "restricted_zone", "no_entry"}
        )

    @staticmethod
    def _is_hazard(obstacle):
        kind = str(
            obstacle.get("kind", obstacle.get("type", ""))
        ).lower()

        return (
            obstacle.get("hazard") is True
            or obstacle.get("is_hazard") is True
            or kind in {"hazard", "danger", "danger_zone"}
        )

    @staticmethod
    def _is_dynamic(obstacle):
        return (
            obstacle.get("dynamic") is True
            or obstacle.get("is_dynamic") is True
            or obstacle.get("velocity") is not None
        )

    def _obstacle_key(self, obstacle, center, size):
        object_id = obstacle.get("id", obstacle.get("object_id"))

        if object_id is not None:
            return ("id", str(object_id))

        return ("geometry", center, size)

    def _record_geometry(self, destination, obstacle, timestamp):
        center = self.validate_position(obstacle["center"])
        size = self.validate_position(obstacle["size"])

        if any(value <= 0 for value in size):
            raise ValueError("Obstacle dimensions must be positive")

        key = self._obstacle_key(obstacle, center, size)
        previous = destination.get(key)

        velocity = obstacle.get("velocity")

        if velocity is not None:
            velocity = self.validate_position(velocity)
        elif previous is not None:
            elapsed = timestamp - previous["last_seen"]

            if elapsed > 0:
                velocity = tuple(
                    (center[i] - previous["center"][i]) / elapsed
                    for i in range(3)
                )
            else:
                velocity = previous.get(
                    "velocity",
                    (0.0, 0.0, 0.0),
                )
        else:
            velocity = (0.0, 0.0, 0.0)

        destination[key] = {
            "id": key,
            "center": center,
            "size": size,
            "velocity": velocity,
            "dynamic": self._is_dynamic(obstacle) or (
                previous is not None
                and any(abs(v) > 0.01 for v in velocity)
            ),
            "last_seen": timestamp,
        }

    def record_obstacles(self, observation):
        """Ingest ordinary obstacles, moving obstacles and restricted volumes."""
        for obstacle in getattr(observation, "nearby_obstacles", ()) or ():
            if "center" not in obstacle or "size" not in obstacle:
                continue

            if self._is_restricted(obstacle):
                self._record_geometry(
                    self.restricted_zones,
                    obstacle,
                    observation.timestamp,
                )
            elif self._is_hazard(obstacle):
                self._record_geometry(
                    self.obstacles,
                    obstacle,
                    observation.timestamp,
                )
                center = self.validate_position(obstacle["center"])
                radius = float(obstacle.get("radius", 0.0))
                if radius <= 0:
                    # Convert a box-shaped hazard into a conservative sphere.
                    size = self.validate_position(obstacle["size"])
                    radius = sqrt(sum((value / 2.0) ** 2 for value in size))
                hazard_key = obstacle.get("id", ("hazard", center))
                self.hazards[str(hazard_key)] = {
                    "position": center,
                    "radius": radius,
                    "last_seen": observation.timestamp,
                }
            else:
                self._record_geometry(
                    self.obstacles,
                    obstacle,
                    observation.timestamp,
                )

    def record_hazards(self, hazards, timestamp):
        """Store hazards supplied separately by an observation or sensor.

        Accepted records use either {position, radius} or {center, size}.
        Box geometry is conservatively converted to a bounding sphere so the
        route checker can test the complete movement segment.
        """
        for hazard in hazards or ():
            if not isinstance(hazard, dict):
                hazard = vars(hazard)
            raw_position = hazard.get("position", hazard.get("center"))
            if raw_position is None:
                continue
            position = self.validate_position(raw_position)
            radius = float(hazard.get("radius", 0.0))
            if radius <= 0 and hazard.get("size") is not None:
                size = self.validate_position(hazard["size"])
                if any(value <= 0 for value in size):
                    continue
                radius = sqrt(sum((value / 2.0) ** 2 for value in size))
            if not isfinite(radius) or radius <= 0:
                continue
            hazard_id = str(hazard.get("id", ("hazard", position)))
            self.hazards[hazard_id] = {
                "position": position,
                "radius": radius,
                "last_seen": timestamp,
            }

    def is_position_blocked(self, position, margin=0.0):
        position = self.validate_position(position)

        if not isfinite(margin) or margin < 0:
            raise ValueError("Margin must be non-negative and finite")

        for obstacle in self.obstacles.values():
            center = obstacle["center"]
            size = obstacle["size"]

            if all(
                abs(position[i] - center[i])
                <= size[i] / 2.0 + margin
                for i in range(3)
            ):
                return True

        for zone in self.restricted_zones.values():
            center = zone["center"]
            size = zone["size"]

            if all(
                abs(position[i] - center[i])
                <= size[i] / 2.0 + margin
                for i in range(3)
            ):
                return True

        return False

    def record_sensors(self, observation):
        agent_id = observation.agent_id
        history = self.sensor_history[agent_id]

        history.append({
            "timestamp": observation.timestamp,
            "readings": tuple(observation.sensor_readings),
        })

        if len(history) > self.max_sensor_history:
            del history[:-self.max_sensor_history]

    def _find_matching_track(self, position, timestamp):
        best_id = None
        best_distance = self.track_association_distance

        for track_id, track in self.target_estimates.items():
            age = timestamp - track["last_seen"]

            if age < 0 or age > self.max_track_age:
                continue

            distance = self._distance(position, track["position"])

            if distance <= best_distance:
                best_distance = distance
                best_id = track_id

        return best_id

    def _classify_track(self, track):
        history = track["history"]

        if len(history) < 3:
            track["motion_status"] = "unknown"
            track["velocity"] = (0.0, 0.0, 0.0)
            return

        first_position, first_time = history[0]
        last_position, last_time = history[-1]

        elapsed = last_time - first_time

        if elapsed <= 0:
            track["motion_status"] = "unknown"
            track["velocity"] = (0.0, 0.0, 0.0)
            return

        displacement = self._distance(first_position, last_position)

        velocity = tuple(
            (last_position[i] - first_position[i]) / elapsed
            for i in range(3)
        )

        speed = sqrt(sum(component ** 2 for component in velocity))

        track["velocity"] = velocity

        if (
            displacement >= self.movement_threshold
            and speed >= 0.15
        ):
            track["motion_status"] = "moving"
        else:
            track["motion_status"] = "stationary"

    def _update_target_track(self, agent_id, beacon):
        position = self.validate_position(beacon["position"])
        confidence = self._validate_confidence(
            beacon.get("confidence", 0.5)
        )
        timestamp = beacon["timestamp"]

        track_id = self._find_matching_track(position, timestamp)

        if track_id is None:
            track_id = self.next_track_id
            self.next_track_id += 1

            self.target_estimates[track_id] = {
                "track_id": track_id,
                "agent_id": agent_id,
                "position": position,
                "confidence": confidence,
                "strength": beacon.get("strength"),
                "attraction": beacon.get("attraction"),
                "timestamp": timestamp,
                "last_seen": timestamp,
                "observations": 1,
                "motion_status": "unknown",
                "velocity": (0.0, 0.0, 0.0),
                "history": deque(maxlen=20),
            }

            self.target_estimates[track_id]["history"].append(
                (position, timestamp)
            )
            return track_id

        track = self.target_estimates[track_id]

        if timestamp < track["last_seen"]:
            return track_id

        old_position = track["position"]
        old_confidence = track["confidence"]

        new_weight = max(0.35, confidence)
        old_weight = max(0.1, old_confidence)

        updated_position = tuple(
            (
                old_position[i] * old_weight
                + position[i] * new_weight
            ) / (old_weight + new_weight)
            for i in range(3)
        )

        track["confidence"] = min(
            0.99,
            old_confidence
            + (1.0 - old_confidence) * confidence * 0.35,
        )

        track["position"] = updated_position
        track["agent_id"] = agent_id
        track["timestamp"] = timestamp
        track["last_seen"] = timestamp
        track["observations"] += 1
        track["strength"] = beacon.get("strength")
        track["attraction"] = beacon.get("attraction")

        track["history"].append((position, timestamp))
        self._classify_track(track)

        return track_id

    def record_sensor_estimates(self, agent_id, sensor_data):
        for beacon in sensor_data.get("beacons", []):
            self._update_target_track(agent_id, beacon)

        for threat in sensor_data.get("threats", []):
            self.threat_history.append({
                "agent_id": agent_id,
                "position": self.validate_position(threat["position"]),
                "direction": self.validate_position(threat["direction"]),
                "strength": threat["strength"],
                "confidence": threat["confidence"],
                "timestamp": threat["timestamp"],
            })

        self.threat_history = self.threat_history[-500:]

    def record_observation(self, observation, sensor_data=None):
        self.record_visit(
            observation.agent_id,
            observation.own_position,
            observation.timestamp,
        )

        self.record_obstacles(observation)
        self.record_sensors(observation)

        # Some environments expose hazards as a separate observation field;
        # others expose them as part of processed environmental sensor data.
        self.record_hazards(
            getattr(observation, "nearby_hazards", ()) or (),
            observation.timestamp,
        )

        if sensor_data is not None:
            self.record_sensor_estimates(
                observation.agent_id,
                sensor_data,
            )
            self.record_hazards(
                sensor_data.get("hazards", ()),
                observation.timestamp,
            )

        self.remove_stale_tracks(observation.timestamp)

    def record_target_estimate(self, agent_id, estimate, confidence=None):
        position = self.validate_position(estimate)

        if confidence is None:
            confidence = 0.5

        confidence = self._validate_confidence(confidence)
        timestamp = self.last_timestamps.get(agent_id, 0)

        self._update_target_track(
            agent_id,
            {
                "position": position,
                "confidence": confidence,
                "strength": None,
                "attraction": None,
                "timestamp": timestamp,
            },
        )

    def remove_stale_tracks(self, current_timestamp):
        stale_ids = [
            track_id
            for track_id, track in self.target_estimates.items()
            if current_timestamp - track["last_seen"] > self.max_track_age
        ]

        for track_id in stale_ids:
            del self.target_estimates[track_id]

        return len(stale_ids)

    def get_visited_count(self):
        return len(self.visited_cells)

    def get_agent_positions(self):
        return dict(self.agent_positions)

    def get_obstacles(self):
        return list(self.obstacles.values())

    def get_restricted_zones(self):
        return list(self.restricted_zones.values())

    def get_hazards(self):
        return list(self.hazards.values())

    def get_target_estimates(self):
        results = []

        for track in self.target_estimates.values():
            result = {
                key: value
                for key, value in track.items()
                if key != "history"
            }
            result["history"] = list(track["history"])
            results.append(result)

        return results

    def get_threat_history(self):
        return list(self.threat_history)

    def get_sensor_history(self, agent_id):
        return list(self.sensor_history.get(agent_id, []))