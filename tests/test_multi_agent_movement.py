import unittest
from types import SimpleNamespace

from agents.agent_manager import AgentManager
from agents.coordination import MultiAgentCoordinator


class MultiAgentMovementTests(unittest.TestCase):
    def test_overlapping_destinations_are_resolved_without_overlap(self):
        current = {
            "agent_a": (0.0, 0.0, 0.0),
            "agent_b": (4.0, 0.0, 0.0),
        }
        proposed = {
            "agent_a": (2.0, 0.0, 0.0),
            "agent_b": (2.0, 0.0, 0.0),
        }

        resolved = MultiAgentCoordinator.resolve_simultaneous_movements(
            current, proposed, min_separation=0.5
        )

        self.assertEqual(resolved["agent_a"], proposed["agent_a"])
        self.assertEqual(resolved["agent_b"], current["agent_b"])
        self.assertNotEqual(resolved["agent_a"], resolved["agent_b"])

    def test_crossing_movement_paths_are_detected(self):
        conflict = MultiAgentCoordinator.movements_conflict(
            (-2.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (0.0, 0.0, -2.0),
            (0.0, 0.0, 2.0),
            min_separation=0.5,
        )
        self.assertTrue(conflict)

        current = {
            "agent_a": (-2.0, 0.0, 0.0),
            "agent_b": (0.0, 0.0, -2.0),
        }
        proposed = {
            "agent_a": (2.0, 0.0, 0.0),
            "agent_b": (0.0, 0.0, 2.0),
        }
        resolved = MultiAgentCoordinator.resolve_simultaneous_movements(
            current, proposed, min_separation=0.5
        )
        self.assertEqual(resolved["agent_a"], proposed["agent_a"])
        self.assertEqual(resolved["agent_b"], current["agent_b"])

    def test_two_agent_position_swap_is_rejected_for_both_agents(self):
        current = {
            "agent_a": (0.0, 0.0, 0.0),
            "agent_b": (2.0, 0.0, 0.0),
        }
        proposed = {
            "agent_a": current["agent_b"],
            "agent_b": current["agent_a"],
        }

        resolved = MultiAgentCoordinator.resolve_simultaneous_movements(
            current, proposed
        )

        self.assertEqual(resolved, current)

    def test_destroyed_agent_sector_reassignment_regression(self):
        manager = AgentManager(max_agents=3)
        dimensions = (60.0, 20.0, 60.0)
        for agent_id in ("agent_a", "agent_b", "agent_c"):
            manager._register_agent(agent_id)

        before = manager.get_agent_assignments(dimensions)
        self.assertEqual(len(before), 3)

        destroyed = SimpleNamespace(
            agent_id="agent_b",
            own_position=(30.0, 10.0, 30.0),
            agent_destroyed=True,
        )
        manager.observe(destroyed)
        after = manager.get_agent_assignments(dimensions)

        self.assertNotIn("agent_b", after)
        self.assertEqual(len(after), 2)
        self.assertEqual(manager.get_exploration_summary()["destroyed_agents"], 1)

    def test_agents_can_access_shared_exploration_knowledge(self):
        manager = AgentManager()
        shared_position = (10.0, 10.0, 10.0)
        observation = SimpleNamespace(
            agent_id="agent_a",
            timestamp=1.0,
            own_position=shared_position,
            world_dimensions=(40.0, 20.0, 40.0),
            nearby_obstacles=(),
            nearby_hazards=(),
            sensor_readings=(),
            threat_signals=(),
            battery=90.0,
            agent_destroyed=False,
        )

        manager.observe(observation)

        # Agent B consults the same KnowledgeBase instance used by Agent A.
        self.assertTrue(manager.knowledge.has_visited(shared_position))
        self.assertEqual(
            manager.knowledge.get_agent_positions()["agent_a"],
            shared_position,
        )


if __name__ == "__main__":
    unittest.main()
