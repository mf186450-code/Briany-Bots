
from math import dist, isfinite

from algorithms.aco import AdaptiveACO
from core.knowledge_base import KnowledgeBase
from core.sensor_processor import SensorProcessor
from navigation.safety import SafetyNavigator


class AgentManager:
    """Resource-aware, safety-first multi-agent ACO controller."""

    def __init__(
        self,
        knowledge=None,
        aco=None,
        safety=None,
        sensor_processor=None,
        step_size=2.5,
        min_agent_separation=5.0,
        max_agents=3,
        battery_reserve=12.0,
        low_battery_threshold=25.0,
        max_threat_risk=0.70,
        movement_duration=1.0,
        energy_per_distance=0.25,
    ):
        if (
            not isinstance(step_size, (int, float))
            or not isfinite(step_size)
            or step_size <= 0
        ):
            raise ValueError("step_size must be positive and finite")

        if (
            not isinstance(min_agent_separation, (int, float))
            or not isfinite(min_agent_separation)
            or min_agent_separation < 0
        ):
            raise ValueError("Invalid minimum agent separation")

        if not isinstance(max_agents, int) or max_agents < 1:
            raise ValueError("max_agents must be a positive integer")

        if (
            not isinstance(battery_reserve, (int, float))
            or not isfinite(battery_reserve)
            or battery_reserve < 0
        ):
            raise ValueError("battery_reserve must be non-negative")

        if (
            not isinstance(low_battery_threshold, (int, float))
            or not isfinite(low_battery_threshold)
            or low_battery_threshold < battery_reserve
        ):
            raise ValueError(
                "low_battery_threshold must be at least battery_reserve"
            )

        if (
            not isinstance(max_threat_risk, (int, float))
            or not isfinite(max_threat_risk)
            or not 0.0 <= max_threat_risk <= 1.0
        ):
            raise ValueError("max_threat_risk must be between 0 and 1")

        if (
            not isinstance(movement_duration, (int, float))
            or not isfinite(movement_duration)
            or movement_duration <= 0
        ):
            raise ValueError("movement_duration must be positive and finite")

        if (
            not isinstance(energy_per_distance, (int, float))
            or not isfinite(energy_per_distance)
            or energy_per_distance < 0
        ):
            raise ValueError(
                "energy_per_distance must be finite and non-negative"
            )

        self.knowledge = knowledge or KnowledgeBase()
        self.aco = aco or AdaptiveACO()
        self.safety = safety or SafetyNavigator(
            max_threat_risk=max_threat_risk,
            movement_duration=movement_duration,
        )
        self.sensor_processor = sensor_processor or SensorProcessor()

        self.step_size = float(step_size)
        self.min_agent_separation = float(min_agent_separation)
        self.max_agents = max_agents

        self.battery_reserve = float(battery_reserve)
        self.low_battery_threshold = float(low_battery_threshold)
        self.energy_per_distance = float(energy_per_distance)

        self.agent_paths = {}
        self.last_positions = {}
        self.latest_sensor_data = {}
        self.destroyed_agents = set()

        self.agent_order = []
        self.agent_sectors = {}

        self.resource_statistics = {
            "movement_decisions": 0,
            "resource_limited_decisions": 0,
            "revisit_penalties": 0,
            "resource_rejected_candidates": 0,
            "estimated_energy_spent": 0.0,
            "observed_energy_spent": 0.0,
        }

        self.last_battery_levels = {}
        self.estimated_energy_by_agent = {}
        self.observed_energy_by_agent = {}

        # Energy is recorded only after the movement outcome is observed.
        self.pending_movement_energy = {}

    def _register_agent(self, agent_id):
        if agent_id not in self.agent_order:
            self.agent_order.append(agent_id)

        self._refresh_sector_assignments()

    def _refresh_sector_assignments(self):
        """Redistribute exploration sectors among surviving agents."""
        active_agents = [
            agent_id
            for agent_id in self.agent_order
            if agent_id not in self.destroyed_agents
        ]

        self.agent_sectors.clear()

        if not active_agents:
            return

        sector_count = min(len(active_agents), self.max_agents)

        for index, agent_id in enumerate(active_agents):
            self.agent_sectors[agent_id] = index % sector_count

    def get_agent_assignment(self, agent_id, world_dimensions):
        dimensions = self.knowledge.validate_position(world_dimensions)

        self._register_agent(agent_id)

        if agent_id in self.destroyed_agents:
            return None

        active_count = len(self.agent_sectors)

        if active_count == 0:
            return None

        band_width = dimensions[0] / active_count
        sector = self.agent_sectors[agent_id]
        goal_x = band_width * (sector + 0.5)

        return (
            goal_x,
            dimensions[1] / 2,
            dimensions[2] / 2,
        )

    def observe(self, observation):
        """Update shared memory using the latest observation."""
        agent_id = observation.agent_id

        current = self.knowledge.validate_position(
            observation.own_position
        )

        self._register_agent(agent_id)

        if observation.agent_destroyed:
            self.destroyed_agents.add(agent_id)
            self.pending_movement_energy.pop(agent_id, None)
            self._refresh_sector_assignments()
            return current

        sensor_data = self.sensor_processor.process(observation)

        battery_level = float(observation.battery)

        if isfinite(battery_level):
            previous_battery = self.last_battery_levels.get(agent_id)

            if (
                previous_battery is not None
                and battery_level < previous_battery
            ):
                consumed = previous_battery - battery_level

                self.resource_statistics["observed_energy_spent"] += consumed

                self.observed_energy_by_agent[agent_id] = (
                    self.observed_energy_by_agent.get(agent_id, 0.0)
                    + consumed
                )

            self.last_battery_levels[agent_id] = battery_level

        previous = self.last_positions.get(agent_id)
        new_cell = not self.knowledge.has_visited(current)

        # Successful movement into a new cell reinforces the actual route.
        if previous is not None and previous != current and new_cell:
            self.aco.reinforce_route(
                previous,
                current,
                quality=1.0,
            )

        self.knowledge.record_observation(
            observation,
            sensor_data,
        )

        self.latest_sensor_data[agent_id] = sensor_data
        self.last_positions[agent_id] = current

        path = self.agent_paths.setdefault(agent_id, [])

        if not path or path[-1] != current:
            path.append(current)

        return current

    def generate_candidates(self, current_position):
        x, y, z = self.knowledge.validate_position(current_position)
        d = self.step_size

        return [
            (x + d, y, z),
            (x - d, y, z),
            (x, y + d, z),
            (x, y - d, z),
            (x, y, z + d),
            (x, y, z - d),
        ]

    def _get_other_agent_positions(
        self,
        agent_id,
        active_agent_positions=None,
    ):
        positions = self.knowledge.get_agent_positions()

        if active_agent_positions:
            positions.update(active_agent_positions)

        return {
            other_id: self.knowledge.validate_position(position)
            for other_id, position in positions.items()
            if other_id != agent_id
            and other_id not in self.destroyed_agents
        }

    def _separate_agents(self, candidates, other_positions):
        if not other_positions or self.min_agent_separation == 0:
            return candidates

        return [
            candidate
            for candidate in candidates
            if all(
                dist(candidate, other_position)
                >= self.min_agent_separation
                for other_position in other_positions.values()
            )
        ]

    def _calculate_target_strengths(
        self,
        candidates,
        agent_id,
        world_dimensions,
    ):
        """Combine beacon attraction and assigned-sector preference."""
        target_strengths = {}

        goal = self.get_agent_assignment(
            agent_id,
            world_dimensions,
        )

        if goal is None:
            return target_strengths

        active_count = max(1, len(self.agent_sectors))
        band_width = max(
            world_dimensions[0] / active_count,
            0.001,
        )

        targets = self.knowledge.get_target_estimates()

        for candidate in candidates:
            beacon_attraction = 0.0

            for target in targets:
                attraction = target.get("attraction")

                if attraction is None:
                    attraction = target.get("confidence") or 0.0

                distance = dist(candidate, target["position"])

                influence = max(
                    0.0,
                    1.0 - distance / self.sensor_processor.beacon_range,
                )

                beacon_attraction += attraction * influence

            beacon_attraction = min(1.0, beacon_attraction)

            sector_attraction = max(
                0.0,
                1.0 - abs(candidate[0] - goal[0]) / band_width,
            )

            target_strengths[candidate] = min(
                1.0,
                0.65 * beacon_attraction
                + 0.35 * sector_attraction,
            )

        return target_strengths

    def _estimate_movement_energy(self, current, candidate):
        """Estimate battery units consumed by a proposed movement."""
        return self.safety.estimate_movement_energy(
            current,
            candidate,
            energy_per_distance=self.energy_per_distance,
        )

    def _resource_penalty(self, current, candidate, battery):
        """Score energy use and repeated exploration for ACO selection."""
        energy_cost = self._estimate_movement_energy(current, candidate)
        battery_fraction = max(0.0, min(1.0, float(battery) / 100.0))

        energy_fraction = energy_cost / max(float(battery), 1e-9)
        battery_cost = min(1.0, energy_fraction)

        revisit_cost = (
            0.30 if self.knowledge.has_visited(candidate) else 0.0
        )

        if revisit_cost:
            self.resource_statistics["revisit_penalties"] += 1

        low_battery_factor = 1.0 + (1.0 - battery_fraction)

        return min(
            1.0,
            0.65 * battery_cost * low_battery_factor + revisit_cost,
        )

    def _filter_resource_feasible_candidates(
        self,
        current,
        candidates,
        battery,
    ):
        """Reject movements that would breach the battery reserve."""
        feasible = []
        rejected = 0

        for candidate in candidates:
            energy_cost = self._estimate_movement_energy(current, candidate)

            if self.safety.has_battery_reserve(
                battery,
                energy_cost,
                self.battery_reserve,
            ):
                feasible.append(candidate)
            else:
                rejected += 1

        self.resource_statistics["resource_rejected_candidates"] += rejected
        return feasible

    def choose_next_position(
        self,
        observation,
        active_agent_positions=None,
        observation_processed=False,
    ):
        current = (
            self.knowledge.validate_position(observation.own_position)
            if observation_processed
            else self.observe(observation)
        )

        if observation.agent_destroyed:
            return current

        battery = float(observation.battery)

        if not isfinite(battery):
            battery = 0.0

        if battery <= self.battery_reserve:
            self.resource_statistics["resource_limited_decisions"] += 1
            return current

        world_dimensions = self.knowledge.validate_position(
            observation.world_dimensions
        )

        candidates = self.generate_candidates(current)

        safe_candidates, risk_scores = (
            self.safety.filter_safe_candidates(
                current,
                candidates,
                world_dimensions,
                self.knowledge,
                current_timestamp=observation.timestamp,
            )
        )

        if not safe_candidates:
            return current

        resource_feasible_candidates = self._filter_resource_feasible_candidates(
            current,
            safe_candidates,
            battery,
        )

        if not resource_feasible_candidates:
            self.resource_statistics["resource_limited_decisions"] += 1
            return current

        other_positions = self._get_other_agent_positions(
            observation.agent_id,
            active_agent_positions,
        )

        coordinated_candidates = self._separate_agents(
            resource_feasible_candidates,
            other_positions,
        )

        if not coordinated_candidates:
            return current

        target_strengths = self._calculate_target_strengths(
            coordinated_candidates,
            observation.agent_id,
            world_dimensions,
        )

        aco_risk_scores = {}

        for candidate in coordinated_candidates:
            safety_risk = risk_scores.get(
                self.knowledge.cell_key(candidate),
                0.0,
            )

            resource_penalty = self._resource_penalty(
                current,
                candidate,
                battery,
            )

            if battery <= self.low_battery_threshold:
                resource_penalty = min(
                    1.0,
                    resource_penalty + 0.20,
                )

            aco_risk_scores[candidate] = min(
                1.0,
                safety_risk * 0.75 + resource_penalty * 0.25,
            )

        self.resource_statistics["movement_decisions"] += 1

        selected = self.aco.choose_next_position(
            current_position=current,
            candidates=coordinated_candidates,
            target_strengths=target_strengths,
            risk_scores=aco_risk_scores,
            agent_id=observation.agent_id,
        )

        if selected is None:
            return current

        selected = self.knowledge.validate_position(selected)

        if selected == current:
            return current

        selected_cost = self._estimate_movement_energy(current, selected)

        if not self.safety.has_battery_reserve(
            battery,
            selected_cost,
            self.battery_reserve,
        ):
            self.resource_statistics["resource_limited_decisions"] += 1
            return current

        # Do not count a planned movement as completed energy consumption.
        # main.py records the outcome after Oracle returns the observation.
        self.pending_movement_energy[observation.agent_id] = selected_cost

        return selected

    def record_movement_outcome(
        self,
        agent_id,
        start_position,
        intended_position,
        actual_position,
        agent_destroyed=False,
    ):
        """Record energy and penalize routes that did not achieve movement."""
        start = self.knowledge.validate_position(start_position)
        intended = self.knowledge.validate_position(intended_position)
        actual = self.knowledge.validate_position(actual_position)

        if intended == start:
            self.pending_movement_energy.pop(agent_id, None)
            return "stationary"

        if agent_destroyed or actual == start:
            self.aco.penalize_route(
                start,
                intended,
                penalty=1.0,
            )
            self.pending_movement_energy.pop(agent_id, None)
            return "failed"

        if actual != intended:
            self.aco.penalize_route(
                start,
                intended,
                penalty=1.0,
            )

        # Successful movement is reinforced by observe() when the new
        # position is ingested. Record the energy actually associated
        # with the completed movement here.
        actual_energy = self._estimate_movement_energy(start, actual)

        self.resource_statistics["estimated_energy_spent"] += actual_energy

        self.estimated_energy_by_agent[agent_id] = (
            self.estimated_energy_by_agent.get(agent_id, 0.0)
            + actual_energy
        )

        self.pending_movement_energy.pop(agent_id, None)

        return "successful"

    def complete_round(self):
        """Apply pheromone evaporation once after each completed round."""
        self.aco.evaporate()

    def get_agent_paths(self):
        return {
            agent_id: list(path)
            for agent_id, path in self.agent_paths.items()
        }

    def get_agent_assignments(self, world_dimensions):
        self._refresh_sector_assignments()

        return {
            agent_id: self.get_agent_assignment(
                agent_id,
                world_dimensions,
            )
            for agent_id in self.agent_order
            if agent_id not in self.destroyed_agents
        }

    def get_exploration_summary(self):
        active_count = sum(
            1
            for agent_id in self.agent_order
            if agent_id not in self.destroyed_agents
        )

        return {
            "visited_cells": self.knowledge.get_visited_count(),
            "registered_agents": len(self.agent_order),
            "active_agents": active_count,
            "destroyed_agents": len(self.destroyed_agents),
            "pheromone_trails": len(self.aco.pheromone),
            "aco_statistics": self.aco.get_summary(),
            "known_obstacles": len(self.knowledge.get_obstacles()),
            "known_restricted_zones": len(
                self.knowledge.get_restricted_zones()
            ),
            "known_hazards": len(self.knowledge.get_hazards()),
            "known_threats": len(self.knowledge.get_threat_history()),
            "target_estimates": len(
                self.knowledge.get_target_estimates()
            ),
            "assigned_sectors": len(self.agent_sectors),
            "resource_statistics": dict(self.resource_statistics),
            "estimated_energy_by_agent": dict(
                self.estimated_energy_by_agent
            ),
            "observed_energy_by_agent": dict(
                self.observed_energy_by_agent
            ),
        }
