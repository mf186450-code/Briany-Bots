
import unittest

from agents.coordination import MultiAgentCoordinator


class CoordinationRegressionTests(unittest.TestCase):

    def test_agent_cannot_move_into_stationary_agent(self):
        current_positions = {
            "agent-1": (0.0, 0.0, 0.0),
            "agent-2": (2.0, 0.0, 0.0),
        }

        proposed_positions = {
            "agent-1": (2.0, 0.0, 0.0),
        }

        result = MultiAgentCoordinator.resolve_simultaneous_movements(
            current_positions,
            proposed_positions,
            min_separation=0.5,
        )

        self.assertEqual(result, current_positions)

    def test_three_agents_cannot_converge_on_same_destination(self):
        current_positions = {
            "agent-1": (0.0, 0.0, 0.0),
            "agent-2": (4.0, 0.0, 0.0),
            "agent-3": (2.0, 0.0, 4.0),
        }

        shared_destination = (2.0, 0.0, 2.0)

        proposed_positions = {
            "agent-1": shared_destination,
            "agent-2": shared_destination,
            "agent-3": shared_destination,
        }

        result = MultiAgentCoordinator.resolve_simultaneous_movements(
            current_positions,
            proposed_positions,
            min_separation=0.5,
        )

        # The first proposal is accepted.
        self.assertEqual(result["agent-1"], shared_destination)

        # The other two proposals are rejected.
        self.assertEqual(result["agent-2"], current_positions["agent-2"])
        self.assertEqual(result["agent-3"], current_positions["agent-3"])

        # No two agents occupy the same final position.
        final_positions = list(result.values())
        self.assertEqual(len(final_positions), len(set(final_positions)))

    def test_shared_observation_is_protected_from_original_mutation(self):
        coordinator = MultiAgentCoordinator(
            agent_ids=["agent-1", "agent-2", "agent-3"]
        )

        observation = {
            "timestamp": 1,
            "position": (1.0, 0.0, 1.0),
            "nearby_obstacles": [
                {"center": [2.0, 0.0, 2.0], "size": [1.0, 1.0, 1.0]}
            ],
        }

        coordinator.share_observation("agent-1", observation)

        # Modify the original observation after sharing.
        observation["nearby_obstacles"][0]["center"][0] = 999.0

        stored = coordinator.get_shared_observations()

        self.assertEqual(
            stored[0]["nearby_obstacles"][0]["center"][0],
            2.0,
        )

    def test_shared_observation_is_protected_from_recipient_mutation(self):
        coordinator = MultiAgentCoordinator(
            agent_ids=["agent-1", "agent-2", "agent-3"]
        )

        coordinator.share_observation(
            "agent-1",
            {
                "timestamp": 1,
                "position": (1.0, 0.0, 1.0),
                "nearby_obstacles": [
                    {"center": [2.0, 0.0, 2.0]}
                ],
            },
        )

        received = coordinator.get_shared_observations()

        # Modify the copy received by another agent.
        received[0]["nearby_obstacles"][0]["center"][0] = 999.0

        # The coordinator's stored information must remain unchanged.
        stored = coordinator.get_shared_observations()

        self.assertEqual(
            stored[0]["nearby_obstacles"][0]["center"][0],
            2.0,
        )


if __name__ == "__main__":
    unittest.main()
