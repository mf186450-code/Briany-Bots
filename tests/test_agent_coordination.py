
import unittest
from types import SimpleNamespace

from agents.agent_manager import AgentManager


class AgentCoordinationTests(unittest.TestCase):

    def test_destroyed_agent_sector_is_reassigned(self):
        manager = AgentManager(max_agents=3)
        dimensions = (60, 20, 60)

        for agent_id in ("agent_1", "agent_2", "agent_3"):
            manager._register_agent(agent_id)

        initial = manager.get_agent_assignments(dimensions)

        self.assertEqual(len(initial), 3)

        destroyed_observation = SimpleNamespace(
            agent_id="agent_2",
            own_position=(30, 10, 30),
            agent_destroyed=True,
        )

        manager.observe(destroyed_observation)

        updated = manager.get_agent_assignments(dimensions)

        self.assertEqual(len(updated), 2)
        self.assertNotIn("agent_2", updated)
        self.assertEqual(updated["agent_1"][0], 15.0)
        self.assertEqual(updated["agent_3"][0], 45.0)

    def test_destroyed_agent_is_not_active(self):
        manager = AgentManager()

        for agent_id in ("agent_1", "agent_2", "agent_3"):
            manager._register_agent(agent_id)

        manager.destroyed_agents.add("agent_2")
        manager._refresh_sector_assignments()

        summary = manager.get_exploration_summary()

        self.assertEqual(summary["active_agents"], 2)
        self.assertEqual(summary["destroyed_agents"], 1)
        self.assertEqual(summary["assigned_sectors"], 2)


if __name__ == "__main__":
    unittest.main()
