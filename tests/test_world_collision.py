
import unittest

from simulation.world import Box, Hazard, UnknownWorld


class WorldCollisionTests(unittest.TestCase):

    def setUp(self):
        self.world = UnknownWorld(seed=42)
        self.agent = self.world.agents["agent_1"]

        # Use controlled geometry for predictable tests.
        self.world.obstacles = []
        self.world.restricted_zones = []
        self.world.hazards = []

    def test_agent_cannot_pass_through_obstacle(self):
        self.world.obstacles = [
            Box("test_wall", (5, 1, 2), (1, 4, 4))
        ]

        result = self.world.move_agent("agent_1", (8, 1, 2))

        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "obstacle_collision")
        self.assertEqual(self.agent.position, (2.0, 1.0, 2.0))

    def test_agent_cannot_cross_restricted_zone(self):
        self.world.restricted_zones = [
            Box("test_restricted", (5, 1, 2), (1, 4, 4), "restricted")
        ]

        result = self.world.move_agent("agent_1", (8, 1, 2))

        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "restricted_zone")
        self.assertEqual(self.agent.position, (2.0, 1.0, 2.0))

    def test_crossing_hazard_causes_damage(self):
        self.world.hazards = [
            Hazard("test_hazard", (5, 1, 2), 1.0, 15.0)
        ]

        result = self.world.move_agent("agent_1", (8, 1, 2))

        self.assertTrue(result["accepted"])
        self.assertEqual(result["health"], 85.0)
        self.assertTrue(result["alive"])

    def test_safe_path_does_not_trigger_collision_or_damage(self):
        result = self.world.move_agent("agent_1", (4, 1, 2))

        self.assertTrue(result["accepted"])
        self.assertEqual(result["position"], (4.0, 1.0, 2.0))
        self.assertEqual(result["health"], 100.0)

    def test_rejected_movement_does_not_consume_battery(self):
        self.world.obstacles = [
            Box("test_wall", (5, 1, 2), (1, 4, 4))
        ]

        original_battery = self.agent.battery
        original_position = self.agent.position
        original_path_length = len(self.agent.path)

        result = self.world.move_agent("agent_1", (8, 1, 2))

        self.assertFalse(result["accepted"])
        self.assertEqual(self.agent.battery, original_battery)
        self.assertEqual(self.agent.position, original_position)
        self.assertEqual(len(self.agent.path), original_path_length)


if __name__ == "__main__":
    unittest.main()
