import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

from main import _collect_scans, _share_observations


@dataclass(frozen=True)
class Signal:
    direction: tuple
    strength: float


@dataclass(frozen=True)
class Reading:
    direction: tuple
    strength: float
    signal_type: str = "beacon"


@dataclass(frozen=True)
class FakeObservation:
    """Dataclass-shaped SDK observation for testing dataclasses.replace."""
    agent_id: str
    timestamp: int
    own_position: tuple
    world_dimensions: tuple
    nearby_obstacles: tuple
    sensor_readings: tuple
    battery: float
    episode_done: bool
    threat_signals: tuple = ()
    agent_destroyed: bool = False


def make_observation(
    agent_id,
    *,
    destroyed=False,
    readings=(),
    threats=(),
):
    return FakeObservation(
        agent_id=agent_id,
        timestamp=4,
        own_position=(1.0, 2.0, 3.0),
        world_dimensions=(50.0, 50.0, 50.0),
        nearby_obstacles=({"center": (4.0, 2.0, 3.0)},),
        sensor_readings=tuple(readings),
        battery=87.5,
        episode_done=False,
        threat_signals=tuple(threats),
        agent_destroyed=destroyed,
    )


class ScanIntegrationTests(unittest.TestCase):
    def test_scan_readings_and_threats_are_added_to_observation(self):
        old_reading = Reading((1.0, 0.0, 0.0), 0.3)
        new_reading = Reading((0.0, 1.0, 0.0), 0.8)
        new_threat = Signal((0.0, 0.0, 1.0), 0.6)

        oracle = Mock()
        oracle.scan_result.return_value = SimpleNamespace(
            readings=(new_reading,),
            threat_signals=(new_threat,),
            agent_destroyed=False,
        )

        original = make_observation(
            "agent-1",
            readings=(old_reading,),
        )
        updated = _collect_scans(
            oracle,
            {"agent-1": original},
        )

        result = updated["agent-1"]
        self.assertEqual(
            result.sensor_readings,
            (old_reading, new_reading),
        )
        self.assertEqual(result.threat_signals, (new_threat,))
        self.assertFalse(result.agent_destroyed)
        oracle.scan_result.assert_called_once_with("agent-1")

    def test_scan_can_mark_agent_destroyed(self):
        oracle = Mock()
        oracle.scan_result.return_value = SimpleNamespace(
            readings=(),
            threat_signals=(),
            agent_destroyed=True,
        )

        updated = _collect_scans(
            oracle,
            {"agent-1": make_observation("agent-1")},
        )

        self.assertTrue(updated["agent-1"].agent_destroyed)

    def test_destroyed_agent_is_not_scanned(self):
        oracle = Mock()
        original = make_observation("agent-1", destroyed=True)

        updated = _collect_scans(
            oracle,
            {"agent-1": original},
        )

        oracle.scan_result.assert_not_called()
        self.assertIs(updated["agent-1"], original)


class CommunicationIntegrationTests(unittest.TestCase):
    def test_sends_position_sensor_obstacle_and_threat_data(self):
        reading = Reading((1.0, 0.0, 0.0), 0.7)
        threat = Signal((0.0, 1.0, 0.0), 0.4)
        observation = make_observation(
            "agent-1",
            readings=(reading,),
            threats=(threat,),
        )

        oracle = Mock()
        _share_observations(oracle, {"agent-1": observation})

        oracle.communicate.assert_called_once()
        kwargs = oracle.communicate.call_args.kwargs

        self.assertEqual(kwargs["sender_id"], "agent-1")
        payload = kwargs["payload"]
        self.assertEqual(payload["type"], "exploration_update")
        self.assertEqual(payload["timestamp"], 4)
        self.assertEqual(payload["position"], [1.0, 2.0, 3.0])
        self.assertEqual(payload["battery"], 87.5)
        self.assertEqual(len(payload["nearby_obstacles"]), 1)
        self.assertEqual(len(payload["sensor_readings"]), 1)
        self.assertEqual(len(payload["threat_signals"]), 1)
        self.assertEqual(
            payload["sensor_readings"][0]["strength"],
            0.7,
        )
        self.assertEqual(
            payload["threat_signals"][0]["strength"],
            0.4,
        )

    def test_does_not_send_updates_for_destroyed_agent(self):
        oracle = Mock()
        observation = make_observation(
            "agent-1",
            destroyed=True,
        )

        _share_observations(oracle, {"agent-1": observation})

        oracle.communicate.assert_not_called()

    def test_sends_separate_updates_for_each_surviving_agent(self):
        oracle = Mock()
        observations = {
            "agent-1": make_observation("agent-1"),
            "agent-2": make_observation("agent-2"),
        }

        _share_observations(oracle, observations)

        self.assertEqual(oracle.communicate.call_count, 2)
        sent_ids = {
            call.kwargs["sender_id"]
            for call in oracle.communicate.call_args_list
        }
        self.assertEqual(sent_ids, {"agent-1", "agent-2"})


if __name__ == "__main__":
    unittest.main()
