import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from main import _report_discoveries


def make_observation(position, destroyed=False):
    return SimpleNamespace(
        own_position=position,
        agent_destroyed=destroyed,
    )


def make_track(
    track_id="target-1",
    confidence=0.85,
    history=((1.0, 1), (2.0, 2)),
    position=(10.0, 10.0, 10.0),
    agent_id="agent-1",
):
    return {
        "track_id": track_id,
        "confidence": confidence,
        "history": list(history),
        "position": position,
        "agent_id": agent_id,
    }


class DiscoveryReportingTests(unittest.TestCase):
    def setUp(self):
        self.oracle = Mock()
        self.manager = SimpleNamespace(
            knowledge=SimpleNamespace(
                get_target_estimates=Mock(return_value=[make_track()])
            )
        )
        self.observations = {
            "agent-1": make_observation((0.0, 0.0, 0.0)),
            "agent-2": make_observation((20.0, 20.0, 20.0)),
        }
        self.reported = set()

    def test_reports_qualified_track_once(self):
        _report_discoveries(
            self.oracle, self.manager, self.observations, self.reported
        )
        _report_discoveries(
            self.oracle, self.manager, self.observations, self.reported
        )

        self.oracle.report_discovery.assert_called_once_with(
            agent_id="agent-1",
            estimate=[10.0, 10.0, 10.0],
        )
        self.assertIn("target-1", self.reported)

    def test_does_not_report_low_confidence_track(self):
        self.manager.knowledge.get_target_estimates.return_value = [
            make_track(confidence=0.69)
        ]

        _report_discoveries(
            self.oracle, self.manager, self.observations, self.reported
        )

        self.oracle.report_discovery.assert_not_called()
        self.assertEqual(self.reported, set())

    def test_does_not_report_track_with_only_one_timestamp(self):
        self.manager.knowledge.get_target_estimates.return_value = [
            make_track(history=((1.0, 7), (2.0, 7)))
        ]

        _report_discoveries(
            self.oracle, self.manager, self.observations, self.reported
        )

        self.oracle.report_discovery.assert_not_called()

    def test_uses_nearest_surviving_agent_if_original_is_destroyed(self):
        self.observations["agent-1"] = make_observation(
            (0.0, 0.0, 0.0), destroyed=True
        )
        self.observations["agent-2"] = make_observation(
            (9.0, 10.0, 10.0)
        )

        _report_discoveries(
            self.oracle, self.manager, self.observations, self.reported
        )

        self.oracle.report_discovery.assert_called_once_with(
            agent_id="agent-2",
            estimate=[10.0, 10.0, 10.0],
        )

    def test_does_not_report_when_all_agents_are_destroyed(self):
        self.observations = {
            "agent-1": make_observation((0.0, 0.0, 0.0), destroyed=True)
        }

        _report_discoveries(
            self.oracle, self.manager, self.observations, self.reported
        )

        self.oracle.report_discovery.assert_not_called()

    def test_does_not_mark_track_reported_if_api_call_fails(self):
        self.oracle.report_discovery.side_effect = RuntimeError("API failure")

        with self.assertRaises(RuntimeError):
            _report_discoveries(
                self.oracle, self.manager, self.observations, self.reported
            )

        self.assertNotIn("target-1", self.reported)


if __name__ == "__main__":
    unittest.main()
