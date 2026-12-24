
import unittest
from types import SimpleNamespace

from agents.agent_manager import AgentManager
from evaluation.metrics import ExplorationMetrics
from navigation.safety import SafetyNavigator


class RecordingACO:
    def __init__(self, choose_lowest_risk=False):
        self.received_candidates = []
        self.risk_scores = {}
        self.choose_lowest_risk = choose_lowest_risk
        self.penalized_routes = []

    def reinforce_route(self, *args, **kwargs):
        pass

    def penalize_route(self, *args, **kwargs):
        self.penalized_routes.append((args, kwargs))

    def choose_next_position(self, **kwargs):
        self.received_candidates = list(kwargs["candidates"])
        self.risk_scores = dict(kwargs.get("risk_scores") or {})

        if not self.received_candidates:
            return None

        if self.choose_lowest_risk:
            return min(
                self.received_candidates,
                key=lambda point: self.risk_scores.get(point, 0.0),
            )

        return self.received_candidates[0]


class ResourceManagementTests(unittest.TestCase):

    @staticmethod
    def observation(
        battery,
        position=(10.0, 10.0, 10.0),
        timestamp=1.0,
    ):
        return SimpleNamespace(
            agent_id="resource-agent",
            timestamp=timestamp,
            own_position=position,
            world_dimensions=(40.0, 40.0, 40.0),
            nearby_obstacles=(),
            nearby_hazards=(),
            sensor_readings=(),
            threat_signals=(),
            battery=battery,
            agent_destroyed=False,
        )

    def test_movement_energy_estimate_matches_simulator_cost(self):
        energy = SafetyNavigator.estimate_movement_energy(
            (0.0, 0.0, 0.0),
            (2.5, 0.0, 0.0),
            energy_per_distance=0.25,
        )

        self.assertAlmostEqual(energy, 0.625)

    def test_low_battery_decision_prefers_lower_energy_route(self):
        aco = RecordingACO(choose_lowest_risk=True)

        manager = AgentManager(
            aco=aco,
            min_agent_separation=0.0,
            battery_reserve=5.0,
            low_battery_threshold=25.0,
        )

        manager.generate_candidates = lambda current: [
            (11.0, 10.0, 10.0),
            (12.0, 10.0, 10.0),
        ]

        selected = manager.choose_next_position(
            self.observation(battery=20.0)
        )

        self.assertEqual(selected, (11.0, 10.0, 10.0))

        self.assertGreater(
            aco.risk_scores[(12.0, 10.0, 10.0)],
            aco.risk_scores[(11.0, 10.0, 10.0)],
        )

    def test_movement_rejected_when_it_would_breach_battery_reserve(self):
        aco = RecordingACO()

        manager = AgentManager(
            aco=aco,
            min_agent_separation=0.0,
            battery_reserve=12.0,
            energy_per_distance=0.25,
        )

        current = (10.0, 10.0, 10.0)

        selected = manager.choose_next_position(
            self.observation(
                battery=12.5,
                position=current,
            )
        )

        self.assertEqual(selected, current)
        self.assertEqual(aco.received_candidates, [])

        self.assertGreater(
            manager.resource_statistics["resource_rejected_candidates"],
            0,
        )

    def test_movement_accepted_when_sufficient_battery_remains(self):
        aco = RecordingACO()

        manager = AgentManager(
            aco=aco,
            min_agent_separation=0.0,
            battery_reserve=12.0,
            energy_per_distance=0.25,
        )

        current = (10.0, 10.0, 10.0)

        selected = manager.choose_next_position(
            self.observation(
                battery=13.0,
                position=current,
            )
        )

        self.assertNotEqual(selected, current)

        energy_cost = manager._estimate_movement_energy(
            current,
            selected,
        )

        self.assertGreaterEqual(
            13.0 - energy_cost,
            12.0,
        )

        # Selecting a destination is not proof that movement happened.
        self.assertAlmostEqual(
            manager.resource_statistics["estimated_energy_spent"],
            0.0,
        )

        manager.record_movement_outcome(
            agent_id="resource-agent",
            start_position=current,
            intended_position=selected,
            actual_position=selected,
        )

        self.assertAlmostEqual(
            manager.resource_statistics["estimated_energy_spent"],
            energy_cost,
        )

    def test_failed_movement_does_not_count_energy_as_spent(self):
        aco = RecordingACO()

        manager = AgentManager(
            aco=aco,
            min_agent_separation=0.0,
            battery_reserve=12.0,
        )

        current = (10.0, 10.0, 10.0)

        selected = manager.choose_next_position(
            self.observation(battery=50.0, position=current)
        )

        self.assertNotEqual(selected, current)

        result = manager.record_movement_outcome(
            agent_id="resource-agent",
            start_position=current,
            intended_position=selected,
            actual_position=current,
        )

        self.assertEqual(result, "failed")
        self.assertAlmostEqual(
            manager.resource_statistics["estimated_energy_spent"],
            0.0,
        )
        self.assertEqual(len(aco.penalized_routes), 1)

    def test_resource_consumption_is_recorded_correctly(self):
        metrics = ExplorationMetrics()

        self.assertEqual(
            metrics.record_battery_level("agent-1", 100.0),
            0.0,
        )

        self.assertAlmostEqual(
            metrics.record_battery_level("agent-1", 99.375),
            0.625,
        )

        self.assertAlmostEqual(
            metrics.record_battery_level("agent-1", 98.75),
            0.625,
        )

        metrics.record_estimated_energy("agent-1", 0.625)
        metrics.record_estimated_energy("agent-2", 0.25)

        summary = metrics.get_summary()

        self.assertAlmostEqual(
            summary["total_energy_consumption"],
            1.25,
        )

        self.assertAlmostEqual(
            summary["total_estimated_energy"],
            0.875,
        )

        self.assertAlmostEqual(
            summary["agent_energy_consumption"]["agent-1"],
            1.25,
        )

        self.assertAlmostEqual(
            summary["estimated_energy_by_agent"]["agent-2"],
            0.25,
        )


if __name__ == "__main__":
    unittest.main()
