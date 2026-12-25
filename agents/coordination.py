
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from math import ceil, isfinite, sqrt
from typing import Optional


Vector3 = tuple[float, float, float]


class MultiAgentCoordinator:
    """
    Shared coordination system for multiple exploration agents.

    Responsibilities:
    - Assign exploration sectors.
    - Track visited positions.
    - Share sensor observations and discoveries.
    - Discourage duplicate exploration.
    - Reassign sectors when an agent is destroyed.

    All agents must use the same coordinator instance to share knowledge.
    """

    def __init__(
        self,
        agent_ids: list[str],
        world_dimensions: Vector3 = (50.0, 20.0, 50.0),
        sector_count: int = 9,
        cell_size: float = 2.0,
    ):
        if not agent_ids:
            raise ValueError("At least one agent is required.")
        if len(set(agent_ids)) != len(agent_ids):
            raise ValueError("Agent IDs must be unique.")
        if (
            len(world_dimensions) != 3
            or any(not isfinite(v) or v <= 0 for v in world_dimensions)
        ):
            raise ValueError(
                "World dimensions must contain three positive finite values."
            )
        if sector_count < len(agent_ids):
            raise ValueError(
                "Sector count must be at least the number of agents."
            )
        if not isfinite(cell_size) or cell_size <= 0:
            raise ValueError("Cell size must be positive and finite.")

        self.agent_ids = list(agent_ids)
        self.active_agents = set(agent_ids)
        self.world_dimensions = tuple(float(v) for v in world_dimensions)
        self.sector_count = int(sector_count)
        self.cell_size = float(cell_size)

        self.columns = ceil(sqrt(self.sector_count))
        self.rows = ceil(self.sector_count / self.columns)

        self.sectors = self._create_sectors()
        self.assignments: dict[str, list[int]] = {
            agent_id: [] for agent_id in self.agent_ids
        }

        self.visited_cells: set[tuple[int, int]] = set()
        self.agent_visits: dict[str, int] = defaultdict(int)

        self.shared_observations: list[dict] = []
        self.discoveries: dict[str, dict] = {}

        self.destroyed_agents: set[str] = set()
        self.reassignment_count = 0

        self._assign_initial_sectors()

    def _create_sectors(self) -> dict[int, dict]:
        """Divide the X-Z plane into exploration sectors."""
        width, _, depth = self.world_dimensions
        sectors = {}

        for sector_id in range(self.sector_count):
            column = sector_id % self.columns
            row = sector_id // self.columns

            sectors[sector_id] = {
                "x_min": width * column / self.columns,
                "x_max": width * (column + 1) / self.columns,
                "z_min": depth * row / self.rows,
                "z_max": depth * (row + 1) / self.rows,
            }

        return sectors

    def _assign_initial_sectors(self) -> None:
        """Distribute sectors as evenly as possible."""
        for index, sector_id in enumerate(self.sectors):
            agent_id = self.agent_ids[index % len(self.agent_ids)]
            self.assignments[agent_id].append(sector_id)

    def _position_key(self, position) -> Vector3:
        if len(position) != 3:
            raise ValueError("Position must contain three coordinates.")

        point = tuple(float(v) for v in position)

        if not all(
            isfinite(point[i])
            and 0 <= point[i] <= self.world_dimensions[i]
            for i in range(3)
        ):
            raise ValueError("Position is outside the world or not finite.")

        return point

    def get_sector(self, position) -> Optional[int]:
        """Return the sector containing an X-Z position."""
        x, _, z = self._position_key(position)
        width, _, depth = self.world_dimensions

        column = min(
            int(x / width * self.columns),
            self.columns - 1,
        )
        row = min(
            int(z / depth * self.rows),
            self.rows - 1,
        )

        sector_id = row * self.columns + column

        return sector_id if sector_id in self.sectors else None

    def get_sector_bounds(self, sector_id: int) -> dict:
        if sector_id not in self.sectors:
            raise KeyError(f"Unknown sector: {sector_id}")

        return dict(self.sectors[sector_id])

    def get_assignment(self, agent_id: str) -> list[int]:
        if agent_id not in self.assignments:
            raise KeyError(f"Unknown agent: {agent_id}")

        return list(self.assignments[agent_id])

    def is_sector_assigned(self, agent_id: str, position) -> bool:
        """Check whether a position belongs to an agent's assigned sector."""
        if agent_id not in self.active_agents:
            return False

        sector_id = self.get_sector(position)
        return sector_id in self.assignments[agent_id]

    def _cell_key(self, position) -> tuple[int, int]:
        x, _, z = self._position_key(position)

        return (
            int(x / self.cell_size),
            int(z / self.cell_size),
        )

    def report_visit(self, agent_id: str, position) -> dict:
        """Record an agent's visit in shared exploration memory."""
        if agent_id not in self.active_agents:
            raise ValueError("Only active agents can report visits.")

        point = self._position_key(position)
        cell = self._cell_key(point)

        already_visited = cell in self.visited_cells

        self.visited_cells.add(cell)
        self.agent_visits[agent_id] += 1

        return {
            "agent_id": agent_id,
            "cell": cell,
            "already_visited": already_visited,
            "new_cell": not already_visited,
        }

    def was_visited(self, position) -> bool:
        """Check whether a position's exploration cell was already visited."""
        return self._cell_key(position) in self.visited_cells

    def filter_unvisited_candidates(
        self,
        agent_id: str,
        candidates: list[Vector3],
        assigned_sector_only: bool = True,
    ) -> list[Vector3]:
        """
        Keep unvisited candidate positions.

        By default, candidates must also belong to the agent's assigned sectors.
        """
        if agent_id not in self.active_agents:
            return []

        result = []

        for candidate in candidates:
            try:
                point = self._position_key(candidate)
            except (TypeError, ValueError):
                continue

            if self.was_visited(point):
                continue

            if (
                assigned_sector_only
                and not self.is_sector_assigned(agent_id, point)
            ):
                continue

            if point not in result:
                result.append(point)

        return result

    def share_observation(
        self,
        agent_id: str,
        observation: dict,
    ) -> dict:
        """
        Store sensor information for other agents.

        Deep copies prevent the original agent or another recipient
        from modifying the coordinator's stored nested data.
        """
        if agent_id not in self.active_agents:
            raise ValueError("Only active agents can share observations.")

        if not isinstance(observation, dict):
            raise TypeError("Observation must be a dictionary.")

        shared = {
            "agent_id": agent_id,
            "timestamp": deepcopy(observation.get("timestamp")),
            "position": deepcopy(observation.get("position")),
            "target_signals": deepcopy(
                observation.get("target_signals", [])
            ),
            "nearby_obstacles": deepcopy(
                observation.get("nearby_obstacles", [])
            ),
            "nearby_hazards": deepcopy(
                observation.get("nearby_hazards", [])
            ),
        }

        self.shared_observations.append(shared)

        return deepcopy(shared)

    def get_shared_observations(
        self,
        exclude_agent: Optional[str] = None,
    ) -> list[dict]:
        """Return independent copies of shared observations."""
        return [
            deepcopy(observation)
            for observation in self.shared_observations
            if observation["agent_id"] != exclude_agent
        ]

    @staticmethod
    def _segment_distance(start_a, end_a, start_b, end_b) -> float:
        """Return the minimum distance between two 3-D movement segments."""
        u = tuple(end_a[i] - start_a[i] for i in range(3))
        v = tuple(end_b[i] - start_b[i] for i in range(3))
        w = tuple(start_a[i] - start_b[i] for i in range(3))

        a = sum(value * value for value in u)
        b = sum(u[i] * v[i] for i in range(3))
        c = sum(value * value for value in v)
        d = sum(u[i] * w[i] for i in range(3))
        e = sum(v[i] * w[i] for i in range(3))

        denominator = a * c - b * b
        epsilon = 1e-12

        if a <= epsilon and c <= epsilon:
            return sqrt(sum(value * value for value in w))

        if a <= epsilon:
            s = 0.0
            t = max(0.0, min(1.0, e / c))

        elif c <= epsilon:
            t = 0.0
            s = max(0.0, min(1.0, -d / a))

        else:
            s_numerator = b * e - c * d
            t_numerator = a * e - b * d

            s_denominator = denominator
            t_denominator = denominator

            if denominator <= epsilon:
                s_numerator = 0.0
                s_denominator = 1.0
                t_numerator = e
                t_denominator = c

            else:
                if s_numerator < 0.0:
                    s_numerator = 0.0
                    t_numerator = e
                    t_denominator = c

                elif s_numerator > s_denominator:
                    s_numerator = s_denominator
                    t_numerator = e + b
                    t_denominator = c

            if t_numerator < 0.0:
                t_numerator = 0.0

                if -d < 0.0:
                    s_numerator = 0.0

                elif -d > a:
                    s_numerator = s_denominator

                else:
                    s_numerator = -d
                    s_denominator = a

            elif t_numerator > t_denominator:
                t_numerator = t_denominator

                if (-d + b) < 0.0:
                    s_numerator = 0.0

                elif (-d + b) > a:
                    s_numerator = s_denominator

                else:
                    s_numerator = -d + b
                    s_denominator = a

            s = (
                0.0
                if abs(s_numerator) <= epsilon
                else s_numerator / s_denominator
            )
            t = (
                0.0
                if abs(t_numerator) <= epsilon
                else t_numerator / t_denominator
            )

        difference = tuple(
            w[i] + s * u[i] - t * v[i]
            for i in range(3)
        )

        return sqrt(sum(value * value for value in difference))

    @classmethod
    def movements_conflict(
        cls,
        start_a,
        end_a,
        start_b,
        end_b,
        min_separation: float = 0.5,
    ) -> bool:
        """Check destination overlap, path intersection, and direct swaps."""
        if not isfinite(min_separation) or min_separation < 0:
            raise ValueError(
                "Minimum separation must be a non-negative finite number."
            )

        if end_a == start_b and end_b == start_a:
            return True

        destination_distance = sqrt(
            sum(
                (end_a[i] - end_b[i]) ** 2
                for i in range(3)
            )
        )

        if destination_distance <= min_separation:
            return True

        # Multiple agents may share their initial spawn position.
        # Allow them to separate in different directions.
        if start_a == start_b:
            vector_a = tuple(
                end_a[i] - start_a[i] for i in range(3)
            )
            vector_b = tuple(
                end_b[i] - start_b[i] for i in range(3)
            )

            dot_product = sum(
                vector_a[i] * vector_b[i]
                for i in range(3)
            )

            cross_product = (
                vector_a[1] * vector_b[2]
                - vector_a[2] * vector_b[1],
                vector_a[2] * vector_b[0]
                - vector_a[0] * vector_b[2],
                vector_a[0] * vector_b[1]
                - vector_a[1] * vector_b[0],
            )

            cross_magnitude = sqrt(
                sum(value * value for value in cross_product)
            )

            # Reject overlapping paths in the same direction.
            if dot_product > 0 and cross_magnitude <= 1e-9:
                return True

            return False

        return (
            cls._segment_distance(
                start_a,
                end_a,
                start_b,
                end_b,
            )
            <= min_separation
        )

    @classmethod
    def resolve_simultaneous_movements(
        cls,
        current_positions: dict[str, Vector3],
        proposed_positions: dict[str, Vector3],
        min_separation: float = 0.5,
    ) -> dict[str, Vector3]:
        """
        Resolve proposed movements while preventing agent collisions.

        Every proposed movement is checked against:
        - Agents that remain stationary.
        - Agents whose proposals were rejected.
        - Previously accepted movements.

        A movement is rejected if its path comes too close to another
        agent's current or accepted path. Direct swaps are rejected
        for both agents.

        Resolution is deterministic and follows proposal insertion order.
        """
        if not isfinite(min_separation) or min_separation < 0:
            raise ValueError(
                "Minimum separation must be a non-negative finite number."
            )

        starts = {
            agent_id: tuple(position)
            for agent_id, position in current_positions.items()
        }

        final_positions = dict(starts)

        proposals = {
            agent_id: tuple(position)
            for agent_id, position in proposed_positions.items()
            if agent_id in starts
        }

        # Identify direct swaps before resolving individual proposals.
        swap_agents = set()
        proposal_ids = list(proposals)

        for index, first_id in enumerate(proposal_ids):
            for second_id in proposal_ids[index + 1:]:
                if (
                    proposals[first_id] == starts[second_id]
                    and proposals[second_id] == starts[first_id]
                ):
                    swap_agents.update((first_id, second_id))

        accepted = {}

        # Resolve proposals in deterministic insertion order.
        for agent_id, destination in proposals.items():
            if agent_id in swap_agents:
                continue

            start = starts[agent_id]
            conflict = False

            for other_id, other_start in starts.items():
                if other_id == agent_id:
                    continue

                other_end = accepted.get(other_id, other_start)

                if cls.movements_conflict(
                    start,
                    destination,
                    other_start,
                    other_end,
                    min_separation,
                ):
                    conflict = True
                    break

            if not conflict:
                accepted[agent_id] = destination

        final_positions.update(accepted)

        return final_positions

    def report_discovery(
        self,
        agent_id: str,
        target_id: str,
        position=None,
        timestamp=None,
    ) -> dict:
        """Record a discovered target in shared team memory."""
        if agent_id not in self.active_agents:
            raise ValueError("Only active agents can report discoveries.")

        if not target_id:
            raise ValueError("Target ID cannot be empty.")

        if target_id in self.discoveries:
            return {
                "recorded": False,
                "reason": "already_discovered",
                "target_id": target_id,
            }

        discovery = {
            "target_id": target_id,
            "reported_by": agent_id,
            "position": (
                self._position_key(position)
                if position is not None else None
            ),
            "timestamp": timestamp,
        }

        self.discoveries[target_id] = discovery

        return {
            "recorded": True,
            "discovery": deepcopy(discovery),
        }

    def mark_agent_destroyed(self, agent_id: str) -> dict:
        """
        Remove a destroyed agent and redistribute its assigned sectors
        among the remaining active agents.
        """
        if agent_id not in self.assignments:
            raise KeyError(f"Unknown agent: {agent_id}")

        if agent_id not in self.active_agents:
            return {
                "agent_id": agent_id,
                "reassigned_sectors": [],
                "reason": "already_inactive",
            }

        self.active_agents.remove(agent_id)
        self.destroyed_agents.add(agent_id)

        lost_sectors = self.assignments[agent_id]
        self.assignments[agent_id] = []

        if not self.active_agents:
            return {
                "agent_id": agent_id,
                "reassigned_sectors": [],
                "reason": "no_active_agents",
            }

        reassigned = []

        for sector_id in lost_sectors:
            recipient = min(
                self.active_agents,
                key=lambda candidate: (
                    len(self.assignments[candidate]),
                    self.agent_visits[candidate],
                    candidate,
                ),
            )

            self.assignments[recipient].append(sector_id)

            reassigned.append({
                "sector_id": sector_id,
                "assigned_to": recipient,
            })

        self.reassignment_count += len(reassigned)

        return {
            "agent_id": agent_id,
            "reassigned_sectors": reassigned,
            "reason": "sectors_redistributed",
        }

    def get_exploration_summary(self) -> dict:
        total_cells = (
            ceil(self.world_dimensions[0] / self.cell_size)
            * ceil(self.world_dimensions[2] / self.cell_size)
        )

        coverage = (
            len(self.visited_cells) / total_cells * 100
            if total_cells else 0.0
        )

        return {
            "active_agents": len(self.active_agents),
            "destroyed_agents": len(self.destroyed_agents),
            "assigned_sectors": {
                agent_id: list(sectors)
                for agent_id, sectors in self.assignments.items()
            },
            "visited_cells": len(self.visited_cells),
            "estimated_coverage_percent": round(coverage, 2),
            "shared_observations": len(self.shared_observations),
            "discovered_targets": len(self.discoveries),
            "reassigned_sectors": self.reassignment_count,
        }
