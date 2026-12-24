
from math import sqrt, isfinite


class SafetyNavigator:
    """Safety-first 3D route validation for static and moving hazards."""

    def __init__(
        self,
        obstacle_margin=0.5,
        threat_half_life=10.0,
        threat_range=22.0,
        prediction_horizon=3.0,
        path_samples=8,
        movement_duration=1.0,
        max_threat_risk=0.70,
    ):
        numeric = {
            "obstacle_margin": obstacle_margin,
            "threat_half_life": threat_half_life,
            "threat_range": threat_range,
            "prediction_horizon": prediction_horizon,
            "movement_duration": movement_duration,
        }
        for name, value in numeric.items():
            if not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number")

        if obstacle_margin < 0 or threat_half_life <= 0 or threat_range <= 0:
            raise ValueError("Invalid obstacle or threat configuration")

        if prediction_horizon < 0 or movement_duration <= 0:
            raise ValueError(
                "Prediction horizon must be non-negative and movement duration positive"
            )

        if not isinstance(path_samples, int) or path_samples < 2:
            raise ValueError("path_samples must be at least 2")

        if max_threat_risk is not None and (
            not isinstance(max_threat_risk, (int, float))
            or not isfinite(max_threat_risk)
            or not 0.0 <= max_threat_risk <= 1.0
        ):
            raise ValueError("max_threat_risk must be between 0 and 1, or None")

        self.obstacle_margin = float(obstacle_margin)
        self.threat_half_life = float(threat_half_life)
        self.threat_range = float(threat_range)
        self.prediction_horizon = float(prediction_horizon)
        self.path_samples = path_samples
        self.movement_duration = float(movement_duration)
        self.max_threat_risk = (
            None if max_threat_risk is None else float(max_threat_risk)
        )

    @staticmethod
    def _position(position):
        if len(position) != 3:
            raise ValueError("Position must contain three coordinates")

        result = tuple(float(v) for v in position)

        if not all(isfinite(v) for v in result):
            raise ValueError("Coordinates must be finite")

        return result

    @staticmethod
    def _distance(first, second):
        return sqrt(sum(
            (first[i] - second[i]) ** 2
            for i in range(3)
        ))

    @staticmethod
    def _normalize(vector):
        length = sqrt(sum(v * v for v in vector))

        if length == 0:
            return (0.0, 0.0, 0.0)

        return tuple(v / length for v in vector)

    # ---------------------------------------------------------
    # GROUP 2: BATTERY AND RESOURCE MANAGEMENT
    # ---------------------------------------------------------

    @staticmethod
    def estimate_movement_energy(
        start_position,
        destination,
        energy_per_distance=0.25,
    ):
        """
        Estimate battery units consumed by a proposed movement.

        The default coefficient matches the local simulator:
        battery decreases by 0.25 for each unit of travel distance.
        """
        start = SafetyNavigator._position(start_position)
        end = SafetyNavigator._position(destination)

        if (
            not isinstance(energy_per_distance, (int, float))
            or not isfinite(energy_per_distance)
            or energy_per_distance < 0
        ):
            raise ValueError(
                "energy_per_distance must be finite and non-negative"
            )

        return (
            SafetyNavigator._distance(start, end)
            * float(energy_per_distance)
        )

    @staticmethod
    def has_battery_reserve(
        battery,
        energy_cost,
        battery_reserve,
    ):
        """
        Check whether a proposed movement preserves the required reserve.

        A movement is allowed only when:
            battery - energy_cost >= battery_reserve
        """
        values = (battery, energy_cost, battery_reserve)

        if any(
            not isinstance(value, (int, float)) or not isfinite(value)
            for value in values
        ):
            raise ValueError(
                "Battery, energy cost, and reserve must be finite numbers"
            )

        if battery < 0 or energy_cost < 0 or battery_reserve < 0:
            raise ValueError(
                "Battery, energy cost, and reserve cannot be negative"
            )

        return battery - energy_cost >= battery_reserve - 1e-9

    # ---------------------------------------------------------
    # GROUP 1: NAVIGATION AND SAFETY
    # ---------------------------------------------------------

    def is_within_bounds(self, position, world_dimensions):
        position = self._position(position)
        dimensions = self._position(world_dimensions)

        if any(v <= 0 for v in dimensions):
            raise ValueError("World dimensions must be positive")

        return all(
            0 <= position[i] <= dimensions[i]
            for i in range(3)
        )

    @staticmethod
    def _obstacle_velocity(obstacle):
        try:
            velocity = SafetyNavigator._position(
                obstacle.get("velocity", (0.0, 0.0, 0.0))
            )
        except (TypeError, ValueError):
            velocity = (0.0, 0.0, 0.0)

        return velocity

    def _obstacle_state_now(self, obstacle, current_timestamp):
        """Estimate obstacle position and uncertainty from stale data."""
        center = self._position(obstacle["center"])
        velocity = self._obstacle_velocity(obstacle)

        last_seen = obstacle.get("last_seen", current_timestamp)
        age = 0.0

        if current_timestamp is not None and last_seen is not None:
            age = max(
                0.0,
                float(current_timestamp) - float(last_seen),
            )

        extrapolation = min(age, self.prediction_horizon)
        stale_age = max(0.0, age - self.prediction_horizon)

        speed = sqrt(sum(v * v for v in velocity))

        predicted = tuple(
            center[i] + velocity[i] * extrapolation
            for i in range(3)
        )

        uncertainty = speed * stale_age

        return predicted, velocity, uncertainty

    @staticmethod
    def _segment_intersects_aabb(
        start,
        end,
        center,
        size,
        margin=0.0,
    ):
        """Check whether a complete 3D segment intersects an AABB."""
        lower = [
            center[i] - size[i] / 2.0 - margin
            for i in range(3)
        ]

        upper = [
            center[i] + size[i] / 2.0 + margin
            for i in range(3)
        ]

        direction = [
            end[i] - start[i]
            for i in range(3)
        ]

        t_min = 0.0
        t_max = 1.0

        for axis in range(3):
            if abs(direction[axis]) < 1e-10:
                if not lower[axis] <= start[axis] <= upper[axis]:
                    return False
                continue

            t1 = (lower[axis] - start[axis]) / direction[axis]
            t2 = (upper[axis] - start[axis]) / direction[axis]

            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))

            if t_min > t_max:
                return False

        return True

    def _segment_intersects_obstacle(
        self,
        start,
        end,
        obstacle,
        current_timestamp=None,
        movement_duration=None,
    ):
        """Check collision using relative agent/obstacle movement."""
        center, velocity, uncertainty = self._obstacle_state_now(
            obstacle,
            current_timestamp,
        )

        size = self._position(obstacle["size"])

        if any(v <= 0 for v in size):
            raise ValueError("Obstacle dimensions must be positive")

        duration = (
            self.movement_duration
            if movement_duration is None
            else float(movement_duration)
        )

        if duration <= 0 or not isfinite(duration):
            raise ValueError(
                "movement_duration must be positive and finite"
            )

        dynamic = (
            obstacle.get("dynamic", False)
            or any(abs(v) > 1e-10 for v in velocity)
        )

        if dynamic:
            relative_start = tuple(
                start[i] - center[i]
                for i in range(3)
            )

            future_center = tuple(
                center[i] + velocity[i] * duration
                for i in range(3)
            )

            relative_end = tuple(
                end[i] - future_center[i]
                for i in range(3)
            )

            return self._segment_intersects_aabb(
                relative_start,
                relative_end,
                (0.0, 0.0, 0.0),
                size,
                self.obstacle_margin + uncertainty,
            )

        return self._segment_intersects_aabb(
            start,
            end,
            center,
            size,
            self.obstacle_margin + uncertainty,
        )

    def _segment_intersects_sphere(
        self,
        start,
        end,
        center,
        radius,
    ):
        """Check whether a route intersects a spherical hazard."""
        direction = tuple(
            end[i] - start[i]
            for i in range(3)
        )

        length_squared = sum(v * v for v in direction)

        if length_squared <= 1e-12:
            return self._distance(start, center) <= radius

        t = sum(
            (center[i] - start[i]) * direction[i]
            for i in range(3)
        ) / length_squared

        t = max(0.0, min(1.0, t))

        closest = tuple(
            start[i] + t * direction[i]
            for i in range(3)
        )

        return self._distance(closest, center) <= radius

    def _point_inside_box(
        self,
        point,
        center,
        size,
        margin=0.0,
    ):
        return all(
            abs(point[i] - center[i])
            <= size[i] / 2.0 + margin
            for i in range(3)
        )

    def _is_restricted(self, position, knowledge):
        for zone in knowledge.get_restricted_zones():
            if self._point_inside_box(
                position,
                zone["center"],
                zone["size"],
                self.obstacle_margin,
            ):
                return True

        return False

    def is_safe(self, position, world_dimensions, knowledge):
        position = self._position(position)

        if not self.is_within_bounds(position, world_dimensions):
            return False

        if knowledge.is_position_blocked(
            position,
            margin=self.obstacle_margin,
        ):
            return False

        return not self._is_restricted(position, knowledge)

    def _route_threat_risk(
        self,
        start,
        end,
        knowledge,
        current_timestamp=None,
    ):
        """Evaluate threat exposure at multiple points along a route."""
        maximum_risk = 0.0
        accumulated_risk = 0.0

        movement_direction = self._normalize(tuple(
            end[i] - start[i]
            for i in range(3)
        ))

        for index in range(self.path_samples + 1):
            fraction = index / self.path_samples

            point = tuple(
                start[i] + fraction * (end[i] - start[i])
                for i in range(3)
            )

            point_risk = 0.0

            for threat in knowledge.get_threat_history():
                threat_position = self._position(threat["position"])

                strength = max(
                    0.0,
                    min(1.0, float(threat["strength"])),
                )

                confidence = max(
                    0.0,
                    min(1.0, float(threat["confidence"])),
                )

                age = 0.0

                if current_timestamp is not None:
                    age = max(
                        0.0,
                        float(current_timestamp)
                        - float(threat["timestamp"]),
                    )

                decay = 0.5 ** (age / self.threat_half_life)

                distance = self._distance(point, threat_position)

                proximity = max(
                    0.0,
                    1.0 - distance / self.threat_range,
                )

                direction = self._normalize(
                    self._position(threat["direction"])
                )

                alignment = max(
                    0.0,
                    sum(
                        movement_direction[i] * direction[i]
                        for i in range(3)
                    ),
                )

                point_risk += (
                    strength
                    * confidence
                    * decay
                    * max(proximity, alignment * 0.5)
                )

            point_risk = min(1.0, point_risk)

            maximum_risk = max(maximum_risk, point_risk)
            accumulated_risk += point_risk

        average_risk = accumulated_risk / (self.path_samples + 1)

        return min(
            1.0,
            0.65 * maximum_risk + 0.35 * average_risk,
        )

    def risk_score(
        self,
        current_position,
        candidate,
        knowledge,
        current_timestamp=None,
    ):
        return self._route_threat_risk(
            self._position(current_position),
            self._position(candidate),
            knowledge,
            current_timestamp,
        )

    def filter_safe_candidates(
        self,
        current_position,
        candidates,
        world_dimensions,
        knowledge,
        current_timestamp=None,
        movement_duration=None,
    ):
        """Remove unsafe routes before they can reach the ACO algorithm."""
        current_position = self._position(current_position)

        safe_candidates = []
        risk_scores = {}

        obstacles = knowledge.get_obstacles()
        restricted_zones = knowledge.get_restricted_zones()
        hazards = knowledge.get_hazards()

        for candidate in candidates:
            candidate = self._position(candidate)

            if candidate == current_position:
                continue

            if not self.is_safe(
                candidate,
                world_dimensions,
                knowledge,
            ):
                continue

            blocked = any(
                self._segment_intersects_obstacle(
                    current_position,
                    candidate,
                    obstacle,
                    current_timestamp,
                    movement_duration,
                )
                for obstacle in obstacles
            )

            if blocked:
                continue

            if any(
                self._segment_intersects_aabb(
                    current_position,
                    candidate,
                    self._position(zone["center"]),
                    self._position(zone["size"]),
                    self.obstacle_margin,
                )
                for zone in restricted_zones
            ):
                continue

            if any(
                self._segment_intersects_sphere(
                    current_position,
                    candidate,
                    self._position(hazard["position"]),
                    float(hazard["radius"]) + self.obstacle_margin,
                )
                for hazard in hazards
            ):
                continue

            risk = self.risk_score(
                current_position,
                candidate,
                knowledge,
                current_timestamp,
            )

            if (
                self.max_threat_risk is not None
                and risk >= self.max_threat_risk
            ):
                continue

            if candidate not in safe_candidates:
                safe_candidates.append(candidate)
                risk_scores[knowledge.cell_key(candidate)] = risk

        return safe_candidates, risk_scores
