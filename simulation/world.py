
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, sqrt
import random
from typing import Optional


Vector3 = tuple[float, float, float]


def distance(a: Vector3, b: Vector3) -> float:
    return sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def segment_intersects_box(
    start: Vector3,
    end: Vector3,
    box: "Box",
) -> bool:
    """Return True if a movement segment intersects an axis-aligned box."""
    t_min = 0.0
    t_max = 1.0

    for axis in range(3):
        lower = box.center[axis] - box.size[axis] / 2
        upper = box.center[axis] + box.size[axis] / 2
        delta = end[axis] - start[axis]

        if abs(delta) < 1e-12:
            if start[axis] < lower or start[axis] > upper:
                return False
            continue

        t1 = (lower - start[axis]) / delta
        t2 = (upper - start[axis]) / delta

        if t1 > t2:
            t1, t2 = t2, t1

        t_min = max(t_min, t1)
        t_max = min(t_max, t2)

        if t_min > t_max:
            return False

    return True


def point_segment_distance(
    point: Vector3,
    start: Vector3,
    end: Vector3,
) -> float:
    """Return the shortest distance from a point to a 3D line segment."""
    segment = tuple(end[i] - start[i] for i in range(3))
    length_squared = sum(value * value for value in segment)

    if length_squared < 1e-12:
        return distance(point, start)

    projection = sum(
        (point[i] - start[i]) * segment[i]
        for i in range(3)
    ) / length_squared

    t = max(0.0, min(1.0, projection))

    closest = tuple(
        start[i] + t * segment[i]
        for i in range(3)
    )

    return distance(point, closest)


@dataclass
class Box:
    object_id: str
    center: Vector3
    size: Vector3
    kind: str = "obstacle"

    def contains(self, point: Vector3) -> bool:
        return all(
            abs(point[i] - self.center[i]) <= self.size[i] / 2
            for i in range(3)
        )


@dataclass
class Target:
    target_id: str
    position: Vector3
    velocity: Vector3 = (0.0, 0.0, 0.0)
    moving: bool = False
    discovered: bool = False


@dataclass
class Hazard:
    hazard_id: str
    position: Vector3
    radius: float
    damage: float


@dataclass
class Agent:
    agent_id: str
    position: Vector3
    battery: float = 100.0
    health: float = 100.0
    alive: bool = True
    path: list[Vector3] = field(default_factory=list)
    discoveries: list[str] = field(default_factory=list)


class UnknownWorld:
    """
    Independent 3D simulation.

    Agents receive observations, not the hidden target positions.
    Movement is validated along the complete path before acceptance.
    """

    def __init__(
        self,
        dimensions: Vector3 = (50.0, 20.0, 50.0),
        agent_count: int = 3,
        target_count: int = 8,
        seed: Optional[int] = None,
        sensor_range: float = 15.0,
        discovery_range: float = 2.5,
    ):
        if len(dimensions) != 3 or any(
            not isfinite(v) or v <= 0 for v in dimensions
        ):
            raise ValueError("World dimensions must be three positive finite values.")

        if agent_count < 1:
            raise ValueError("At least one agent is required.")

        if target_count < 1:
            raise ValueError("At least one target is required.")

        if (
            not isfinite(sensor_range)
            or not isfinite(discovery_range)
            or sensor_range <= 0
            or discovery_range <= 0
        ):
            raise ValueError("Sensor ranges must be positive and finite.")

        self.dimensions = tuple(float(v) for v in dimensions)
        self.agent_count = agent_count
        self.target_count = target_count
        self.sensor_range = float(sensor_range)
        self.discovery_range = float(discovery_range)
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> dict:
        self.tick = 0
        self.finished = False
        self.agents: dict[str, Agent] = {}
        self.targets: dict[str, Target] = {}
        self.obstacles: list[Box] = []
        self.restricted_zones: list[Box] = []
        self.hazards: list[Hazard] = []

        for i in range(self.agent_count):
            position = (2.0, 1.0, 2.0 + i * 3.0)
            agent_id = f"agent_{i + 1}"

            self.agents[agent_id] = Agent(
                agent_id=agent_id,
                position=position,
                path=[position],
            )

        self._create_environment()
        self._create_targets()

        return {
            "dimensions": self.dimensions,
            "agent_ids": list(self.agents),
            "target_count": len(self.targets),
            "obstacle_count": len(self.obstacles),
            "restricted_zone_count": len(self.restricted_zones),
            "hazard_count": len(self.hazards),
        }

    def _create_environment(self) -> None:
        self.obstacles = [
            Box("wall_1", (15, 4, 15), (8, 8, 10)),
            Box("wall_2", (32, 5, 25), (10, 10, 8)),
            Box("building_1", (20, 3, 38), (12, 6, 8)),
        ]

        self.restricted_zones = [
            Box("restricted_1", (42, 2, 10), (8, 4, 8), "restricted")
        ]

        self.hazards = [
            Hazard("hazard_1", (10, 0, 35), 4.0, 15.0),
            Hazard("hazard_2", (40, 0, 40), 5.0, 20.0),
        ]

    def _create_targets(self) -> None:
        attempts = 0
        created = 0

        while created < self.target_count and attempts < 5000:
            attempts += 1

            x = self.rng.uniform(5, self.dimensions[0] - 5)
            y = self.rng.uniform(1, self.dimensions[1] - 2)
            z = self.rng.uniform(5, self.dimensions[2] - 5)
            position = (round(x, 2), round(y, 2), round(z, 2))

            if self._inside_solid(position):
                continue

            if any(
                distance(position, agent.position) < 8
                for agent in self.agents.values()
            ):
                continue

            moving = created % 3 == 0
            velocity = (
                self.rng.choice([-0.35, 0.35]) if moving else 0.0,
                0.0,
                self.rng.choice([-0.35, 0.35]) if moving else 0.0,
            )

            target_id = f"target_{created + 1}"

            self.targets[target_id] = Target(
                target_id=target_id,
                position=position,
                velocity=velocity,
                moving=moving,
            )

            created += 1

        if created != self.target_count:
            raise RuntimeError("Could not place all targets. Try another seed.")

    def _inside_solid(self, point: Vector3) -> bool:
        return any(box.contains(point) for box in self.obstacles)

    def _inside_restricted(self, point: Vector3) -> bool:
        return any(box.contains(point) for box in self.restricted_zones)

    def _inside_world(self, point: Vector3) -> bool:
        return (
            len(point) == 3
            and all(
                isfinite(point[i])
                and 0.0 <= point[i] <= self.dimensions[i]
                for i in range(3)
            )
        )

    def _path_hits_solid(
        self,
        start: Vector3,
        end: Vector3,
    ) -> bool:
        return any(
            segment_intersects_box(start, end, box)
            for box in self.obstacles
        )

    def _path_hits_restricted(
        self,
        start: Vector3,
        end: Vector3,
    ) -> bool:
        return any(
            segment_intersects_box(start, end, box)
            for box in self.restricted_zones
        )

    def _move_targets(self) -> None:
        for target in self.targets.values():
            if target.discovered or not target.moving:
                continue

            new_position = tuple(
                target.position[i] + target.velocity[i]
                for i in range(3)
            )

            velocity = list(target.velocity)

            for i in (0, 2):
                if (
                    new_position[i] < 2
                    or new_position[i] > self.dimensions[i] - 2
                ):
                    velocity[i] *= -1

            candidate = tuple(
                target.position[i] + velocity[i]
                for i in range(3)
            )

            if self._inside_solid(candidate):
                velocity[0] *= -1
                velocity[2] *= -1

                candidate = tuple(
                    target.position[i] + velocity[i]
                    for i in range(3)
                )

            target.velocity = tuple(velocity)

            if (
                self._inside_world(candidate)
                and not self._inside_solid(candidate)
            ):
                target.position = candidate

    def move_agent(self, agent_id: str, destination: Vector3) -> dict:
        if self.finished:
            raise RuntimeError("Simulation is finished.")

        if agent_id not in self.agents:
            raise KeyError(f"Unknown agent: {agent_id}")

        agent = self.agents[agent_id]

        if not agent.alive:
            return {"accepted": False, "reason": "agent_destroyed"}

        try:
            if len(destination) != 3:
                return {
                    "accepted": False,
                    "reason": "invalid_3d_position",
                }

            destination = tuple(float(v) for v in destination)

        except (TypeError, ValueError, OverflowError):
            return {
                "accepted": False,
                "reason": "invalid_coordinates",
            }

        if not self._inside_world(destination):
            return {"accepted": False, "reason": "outside_world"}

        start = agent.position
        travel = distance(start, destination)

        if travel > 6.0:
            return {
                "accepted": False,
                "reason": "movement_limit_exceeded",
            }

        # Check the complete movement path, not just its endpoint.
        if self._path_hits_solid(start, destination):
            return {
                "accepted": False,
                "reason": "obstacle_collision",
            }

        if self._path_hits_restricted(start, destination):
            return {
                "accepted": False,
                "reason": "restricted_zone",
            }

        # Apply movement and resource cost only after validation.
        agent.position = destination
        agent.path.append(destination)
        agent.battery = max(
            0.0,
            agent.battery - travel * 0.25,
        )

        # Detect hazards anywhere along the movement path.
        for hazard in self.hazards:
            if point_segment_distance(
                hazard.position,
                start,
                destination,
            ) <= hazard.radius:
                agent.health = max(
                    0.0,
                    agent.health - hazard.damage,
                )

        if agent.health <= 0 or agent.battery <= 0:
            agent.alive = False

        return {
            "accepted": True,
            "position": agent.position,
            "battery": round(agent.battery, 2),
            "health": round(agent.health, 2),
            "alive": agent.alive,
        }

    def observe(self, agent_id: str) -> dict:
        if agent_id not in self.agents:
            raise KeyError(f"Unknown agent: {agent_id}")

        agent = self.agents[agent_id]

        if not agent.alive:
            return {
                "agent_id": agent_id,
                "alive": False,
                "position": agent.position,
                "target_signals": [],
                "nearby_obstacles": [],
                "nearby_hazards": [],
            }

        signals = []

        for target in self.targets.values():
            if target.discovered:
                continue

            d = distance(agent.position, target.position)

            if d <= self.sensor_range:
                direction = tuple(
                    (
                        target.position[i] - agent.position[i]
                    ) / max(d, 0.0001)
                    + self.rng.uniform(-0.08, 0.08)
                    for i in range(3)
                )

                magnitude = sqrt(
                    sum(v * v for v in direction)
                ) or 1.0

                direction = tuple(
                    round(v / magnitude, 3)
                    for v in direction
                )

                signals.append({
                    "signal_strength": round(
                        max(0.0, 1.0 - d / self.sensor_range),
                        3,
                    ),
                    "estimated_direction": direction,
                    "confidence": 0.75,
                })

                if d <= self.discovery_range:
                    target.discovered = True
                    agent.discoveries.append(target.target_id)

        nearby_obstacles = [
            {
                "id": box.object_id,
                "center": box.center,
                "size": box.size,
            }
            for box in self.obstacles
            if distance(agent.position, box.center) <= self.sensor_range
        ]

        nearby_hazards = [
            {
                "id": hazard.hazard_id,
                "position": hazard.position,
                "radius": hazard.radius,
                "damage": hazard.damage,
            }
            for hazard in self.hazards
            if distance(
                agent.position,
                hazard.position,
            ) <= self.sensor_range
        ]

        return {
            "agent_id": agent_id,
            "timestamp": self.tick,
            "position": agent.position,
            "world_dimensions": self.dimensions,
            "battery": round(agent.battery, 2),
            "health": round(agent.health, 2),
            "alive": agent.alive,
            "target_signals": signals,
            "nearby_obstacles": nearby_obstacles,
            "nearby_hazards": nearby_hazards,
            "discovered_targets": list(agent.discoveries),
        }

    def step(self, actions: dict[str, Vector3]) -> dict:
        if self.finished:
            raise RuntimeError("Simulation is finished.")

        self.tick += 1
        self._move_targets()

        results = {}

        for agent_id, destination in actions.items():
            results[agent_id] = self.move_agent(
                agent_id,
                destination,
            )

        observations = {
            agent_id: self.observe(agent_id)
            for agent_id in self.agents
        }

        return {
            "tick": self.tick,
            "actions": results,
            "observations": observations,
            "status": self.status(),
        }

    def status(self) -> dict:
        discovered = sum(
            target.discovered
            for target in self.targets.values()
        )

        active = sum(
            agent.alive
            for agent in self.agents.values()
        )

        return {
            "tick": self.tick,
            "total_targets": len(self.targets),
            "discovered_targets": discovered,
            "remaining_targets": len(self.targets) - discovered,
            "active_agents": active,
            "destroyed_agents": len(self.agents) - active,
            "visited_positions": sum(
                len(agent.path)
                for agent in self.agents.values()
            ),
            "average_battery": round(
                sum(
                    agent.battery
                    for agent in self.agents.values()
                ) / len(self.agents),
                2,
            ),
        }

    def finish(self) -> dict:
        self.finished = True
        return self.status()
