
from math import dist, floor, isfinite


class ExplorationMetrics:
    """Track exploration efficiency, survival, and resource usage."""

    def __init__(self, cell_size=2.5):
        if not isinstance(cell_size, (int, float)):
            raise TypeError("cell_size must be numeric")

        if not isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be positive and finite")

        self.cell_size = float(cell_size)

        self.total_steps = 0
        self.discoveries = []
        self.destroyed_agents = set()

        self.agent_positions = {}
        self.agent_distances = {}
        self.agent_visited_cells = {}

        self.unique_cells = set()
        self.total_cell_visits = 0

        self.api_requests = 0
        self.sensor_requests = 0
        self.communication_messages = 0

        # Group 2 resource tracking.
        self.last_battery_levels = {}
        self.agent_energy_consumption = {}
        self.estimated_energy_consumption = {}
        self.total_energy_consumption = 0.0
        self.total_estimated_energy = 0.0

    @staticmethod
    def _position(position):
        if len(position) != 3:
            raise ValueError("Position must contain three coordinates")

        result = tuple(float(value) for value in position)

        if not all(isfinite(value) for value in result):
            raise ValueError("Position coordinates must be finite")

        return result

    def _cell_key(self, position):
        position = self._position(position)

        return tuple(
            floor(value / self.cell_size)
            for value in position
        )

    def record_step(self):
        self.total_steps += 1

    def record_position(self, agent_id, position):
        if not agent_id:
            raise ValueError("Agent ID cannot be empty")

        position = self._position(position)
        previous = self.agent_positions.get(agent_id)

        if previous is not None:
            self.agent_distances[agent_id] = (
                self.agent_distances.get(agent_id, 0.0)
                + dist(previous, position)
            )

        self.agent_positions[agent_id] = position

        cell = self._cell_key(position)

        self.total_cell_visits += 1
        self.unique_cells.add(cell)

        visited = self.agent_visited_cells.setdefault(
            agent_id,
            set(),
        )
        visited.add(cell)

    def record_discovery(self, target_id, position=None):
        if target_id is None:
            raise ValueError("target_id cannot be None")

        if any(
            item["target_id"] == target_id
            for item in self.discoveries
        ):
            return False

        discovery = {
            "target_id": target_id,
            "step": self.total_steps,
            "position": (
                self._position(position)
                if position is not None
                else None
            ),
        }

        self.discoveries.append(discovery)
        return True

    def record_agent_destroyed(self, agent_id):
        if not agent_id:
            raise ValueError("Agent ID cannot be empty")

        self.destroyed_agents.add(agent_id)

    def record_resources(
        self,
        api_requests=0,
        sensor_requests=0,
        communication_messages=0,
    ):
        values = (
            api_requests,
            sensor_requests,
            communication_messages,
        )

        if any(
            not isinstance(value, int) or value < 0
            for value in values
        ):
            raise ValueError(
                "Resource counters must be non-negative integers"
            )

        self.api_requests += api_requests
        self.sensor_requests += sensor_requests
        self.communication_messages += communication_messages

    # ---------------------------------------------------------
    # GROUP 2: BATTERY AND ENERGY TRACKING
    # ---------------------------------------------------------

    def record_battery_level(self, agent_id, battery_level):
        """
        Record an observed battery level.

        When the new level is lower than the previous level,
        the difference is counted as actual energy consumption.
        """
        if not agent_id:
            raise ValueError("Agent ID cannot be empty")

        if (
            not isinstance(battery_level, (int, float))
            or not isfinite(battery_level)
            or battery_level < 0
        ):
            raise ValueError(
                "battery_level must be finite and non-negative"
            )

        battery_level = float(battery_level)
        previous = self.last_battery_levels.get(agent_id)
        consumed = 0.0

        if previous is not None and battery_level < previous:
            consumed = previous - battery_level

            self.agent_energy_consumption[agent_id] = (
                self.agent_energy_consumption.get(agent_id, 0.0)
                + consumed
            )

            self.total_energy_consumption += consumed

        # Also update the baseline if the battery was recharged.
        self.last_battery_levels[agent_id] = battery_level

        return consumed

    def record_estimated_energy(self, agent_id, energy_cost):
        """Record the estimated energy cost of a selected movement."""
        if not agent_id:
            raise ValueError("Agent ID cannot be empty")

        if (
            not isinstance(energy_cost, (int, float))
            or not isfinite(energy_cost)
            or energy_cost < 0
        ):
            raise ValueError(
                "energy_cost must be finite and non-negative"
            )

        energy_cost = float(energy_cost)

        self.estimated_energy_consumption[agent_id] = (
            self.estimated_energy_consumption.get(agent_id, 0.0)
            + energy_cost
        )

        self.total_estimated_energy += energy_cost

        return energy_cost

    def get_total_distance(self):
        return sum(self.agent_distances.values())

    def get_coverage(self, total_cells):
        if not isinstance(total_cells, int) or total_cells <= 0:
            raise ValueError("total_cells must be a positive integer")

        return min(1.0, len(self.unique_cells) / total_cells)

    def get_summary(self):
        return {
            "total_steps": self.total_steps,
            "total_discoveries": len(self.discoveries),
            "destroyed_agents": len(self.destroyed_agents),
            "unique_cells_visited": len(self.unique_cells),
            "total_cell_visits": self.total_cell_visits,
            "repeated_cell_visits": (
                self.total_cell_visits - len(self.unique_cells)
            ),
            "total_distance": round(self.get_total_distance(), 3),
            "api_requests": self.api_requests,
            "sensor_requests": self.sensor_requests,
            "communication_messages": self.communication_messages,
            "total_energy_consumption": round(
                self.total_energy_consumption,
                3,
            ),
            "total_estimated_energy": round(
                self.total_estimated_energy,
                3,
            ),
            "agent_energy_consumption": {
                agent_id: round(value, 3)
                for agent_id, value in self.agent_energy_consumption.items()
            },
            "estimated_energy_by_agent": {
                agent_id: round(value, 3)
                for agent_id, value in self.estimated_energy_consumption.items()
            },
        }
