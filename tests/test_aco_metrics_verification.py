import unittest

from algorithms.aco import AdaptiveACO
from evaluation.metrics import ExplorationMetrics
from agents.agent_manager import AgentManager


class ACOMetricsVerificationTests(unittest.TestCase):
    def test_pheromone_evaporates_after_round(self):
        aco = AdaptiveACO(evaporation_rate=0.2, seed=1)
        start = (0, 0, 0)
        end = (1, 0, 0)
        aco.reinforce_route(start, end, quality=2.0)
        before = aco.get_pheromone(start, end)
        aco.evaporate()
        self.assertAlmostEqual(aco.get_pheromone(start, end), before * 0.8)

    def test_agent_manager_complete_round_triggers_evaporation(self):
        aco = AdaptiveACO(evaporation_rate=0.2, seed=1)
        manager = AgentManager(aco=aco)
        start = (0, 0, 0)
        end = (1, 0, 0)
        aco.reinforce_route(start, end, quality=2.0)
        before = aco.get_pheromone(start, end)
        manager.complete_round()
        self.assertAlmostEqual(aco.get_pheromone(start, end), before * 0.8)

    def test_aco_selects_only_a_valid_candidate(self):
        aco = AdaptiveACO(seed=3)
        current = (0, 0, 0)
        valid = (1, 0, 0)
        selected = aco.choose_next_position(current, [current, valid])
        self.assertEqual(selected, valid)

    def test_successful_and_failed_routes_are_counted(self):
        aco = AdaptiveACO(seed=1)
        aco.reinforce_route((0, 0, 0), (1, 0, 0))
        aco.penalize_route((0, 0, 0), (2, 0, 0))
        summary = aco.get_summary()
        self.assertEqual(summary['successful_routes'], 1)
        self.assertEqual(summary['failed_routes'], 1)

    def test_metrics_record_steps_discovery_and_destruction(self):
        metrics = ExplorationMetrics()
        metrics.record_step()
        metrics.record_position('a1', (0, 0, 0))
        metrics.record_position('a1', (1, 0, 0))
        metrics.record_discovery('target-1', (2, 0, 0))
        metrics.record_agent_destroyed('a2')
        summary = metrics.get_summary()
        self.assertEqual(summary['total_steps'], 1)
        self.assertEqual(summary['total_discoveries'], 1)
        self.assertEqual(summary['destroyed_agents'], 1)
        self.assertAlmostEqual(summary['total_distance'], 1.0)

    def test_metrics_record_resources_and_energy(self):
        metrics = ExplorationMetrics()
        metrics.record_resources(api_requests=4, sensor_requests=3, communication_messages=2)
        metrics.record_battery_level('a1', 100)
        metrics.record_battery_level('a1', 92)
        metrics.record_estimated_energy('a1', 2.5)
        summary = metrics.get_summary()
        self.assertEqual(summary['api_requests'], 4)
        self.assertEqual(summary['sensor_requests'], 3)
        self.assertEqual(summary['communication_messages'], 2)
        self.assertEqual(summary['total_energy_consumption'], 8.0)
        self.assertEqual(summary['total_estimated_energy'], 2.5)


if __name__ == '__main__':
    unittest.main()
