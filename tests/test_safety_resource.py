import unittest
from types import SimpleNamespace

from core.knowledge_base import KnowledgeBase
from core.sensor_processor import SensorProcessor
from navigation.safety import SafetyNavigator
from agents.agent_manager import AgentManager


class SafetyAndHazardTests(unittest.TestCase):
    def setUp(self):
        self.knowledge = KnowledgeBase()
        self.safety = SafetyNavigator(
            obstacle_margin=0.0,
            prediction_horizon=5.0,
            movement_duration=1.0,
            max_threat_risk=0.70,
        )
        self.world = (30.0, 30.0, 30.0)

    @staticmethod
    def observation(**overrides):
        values = {
            "agent_id": "agent_1",
            "timestamp": 1.0,
            "own_position": (10.0, 10.0, 10.0),
            "world_dimensions": (30.0, 30.0, 30.0),
            "nearby_obstacles": (),
            "nearby_hazards": (),
            "sensor_readings": (),
            "threat_signals": (),
            "battery": 100.0,
            "agent_destroyed": False,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_moving_obstacle_position_is_predicted_from_last_observation(self):
        obstacle = {
            "center": (5.0, 5.0, 0.0),
            "size": (1.0, 1.0, 1.0),
            "velocity": (0.0, -2.0, 0.0),
            "dynamic": True,
            "last_seen": 0.0,
        }
        center, velocity, uncertainty = self.safety._obstacle_state_now(
            obstacle, current_timestamp=1.0
        )
        self.assertEqual(center, (5.0, 3.0, 0.0))
        self.assertEqual(velocity, (0.0, -2.0, 0.0))
        self.assertEqual(uncertainty, 0.0)

    def test_obstacle_moving_into_planned_path_is_rejected(self):
        obstacle = {
            "id": "crossing_obstacle",
            "center": (5.0, 5.0, 0.0),
            "size": (0.5, 0.5, 0.5),
            "velocity": (0.0, -10.0, 0.0),
            "dynamic": True,
            "last_seen": 0.0,
        }
        self.knowledge.obstacles["crossing"] = obstacle
        candidates, _ = self.safety.filter_safe_candidates(
            (0.0, 0.0, 0.0), [(10.0, 0.0, 0.0)],
            (20.0, 20.0, 20.0), self.knowledge,
            current_timestamp=0.0,
        )
        self.assertNotIn((10.0, 0.0, 0.0), candidates)

    def test_restricted_zone_destination_is_rejected(self):
        obs = self.observation(nearby_obstacles=({
            "id": "restricted_1",
            "center": (12.5, 10.0, 10.0),
            "size": (2.0, 2.0, 2.0),
            "kind": "restricted_zone",
        },))
        self.knowledge.record_observation(obs)
        self.assertFalse(
            self.safety.is_safe((12.5, 10.0, 10.0), self.world, self.knowledge)
        )

    def test_restricted_zone_crossing_is_rejected_even_when_endpoint_is_clear(self):
        obs = self.observation(nearby_obstacles=({
            "id": "restricted_2",
            "center": (5.0, 0.0, 0.0),
            "size": (1.0, 2.0, 2.0),
            "restricted": True,
        },))
        self.knowledge.record_observation(obs)
        candidates, _ = self.safety.filter_safe_candidates(
            (0.0, 0.0, 0.0), [(10.0, 0.0, 0.0)],
            (20.0, 20.0, 20.0), self.knowledge,
        )
        self.assertEqual(candidates, [])

    def test_separate_hazard_observations_are_ingested(self):
        obs = self.observation(nearby_hazards=({
            "id": "gas_1", "position": (14.0, 10.0, 10.0), "radius": 2.0,
        },))
        processed = SensorProcessor().process(obs)
        self.knowledge.record_observation(obs, processed)
        hazards = self.knowledge.get_hazards()
        self.assertEqual(len(hazards), 1)
        self.assertEqual(hazards[0]["position"], (14.0, 10.0, 10.0))
        self.assertEqual(hazards[0]["radius"], 2.0)

    def test_hazard_intersection_along_path_is_rejected(self):
        self.knowledge.record_hazards([
            {"id": "fire", "position": (5.0, 0.0, 0.0), "radius": 1.0}
        ], timestamp=1.0)
        candidates, _ = self.safety.filter_safe_candidates(
            (0.0, 0.0, 0.0), [(10.0, 0.0, 0.0)],
            (20.0, 20.0, 20.0), self.knowledge,
        )
        self.assertEqual(candidates, [])

    def test_high_threat_route_is_hard_rejected_before_aco(self):
        self.knowledge.record_sensor_estimates("agent_1", {
            "beacons": [],
            "threats": [{
                "position": (5.0, 0.0, 0.0),
                "direction": (1.0, 0.0, 0.0),
                "strength": 1.0,
                "confidence": 1.0,
                "timestamp": 1.0,
            }],
        })
        candidates, _ = self.safety.filter_safe_candidates(
            (0.0, 0.0, 0.0), [(10.0, 0.0, 0.0)],
            (20.0, 20.0, 20.0), self.knowledge,
            current_timestamp=1.0,
        )
        self.assertEqual(candidates, [])

    def test_agent_manager_never_passes_high_threat_candidate_to_aco(self):
        class RecordingACO:
            def __init__(self):
                self.received = None

            def reinforce_route(self, *args, **kwargs):
                pass

            def choose_next_position(self, **kwargs):
                self.received = list(kwargs["candidates"])
                return self.received[0] if self.received else None

        aco = RecordingACO()
        knowledge = KnowledgeBase()
        knowledge.record_sensor_estimates("scout", {
            "beacons": [],
            "threats": [{
                "position": (12.5, 10.0, 10.0),
                "direction": (1.0, 0.0, 0.0),
                "strength": 1.0,
                "confidence": 1.0,
                "timestamp": 1.0,
            }],
        })
        manager = AgentManager(
            knowledge=knowledge,
            aco=aco,
            safety=SafetyNavigator(
                obstacle_margin=0.0,
                threat_range=3.0,
                max_threat_risk=0.70,
            ),
        )
        obs = self.observation(
            agent_id="scout", timestamp=1.0,
            own_position=(10.0, 10.0, 10.0),
        )
        manager.choose_next_position(obs)
        self.assertIsNotNone(aco.received)
        self.assertNotIn((12.5, 10.0, 10.0), aco.received)


if __name__ == "__main__":
    unittest.main()