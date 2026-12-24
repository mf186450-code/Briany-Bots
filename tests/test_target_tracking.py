
import unittest

from core.knowledge_base import KnowledgeBase


class TargetTrackingTests(unittest.TestCase):

    def add_beacon(self, kb, position, timestamp):
        kb.record_sensor_estimates(
            "agent_1",
            {
                "beacons": [{
                    "position": position,
                    "confidence": 0.7,
                    "strength": 0.8,
                    "attraction": 1.0,
                    "timestamp": timestamp,
                }],
                "threats": [],
            },
        )

    def test_repeated_observations_share_one_track(self):
        kb = KnowledgeBase()
        self.add_beacon(kb, (10, 10, 10), 1)
        self.add_beacon(kb, (10.5, 10, 10), 2)

        self.assertEqual(len(kb.get_target_estimates()), 1)

    def test_stationary_target_classification(self):
        kb = KnowledgeBase()
        self.add_beacon(kb, (10, 10, 10), 1)
        self.add_beacon(kb, (10.2, 10, 10), 2)
        self.add_beacon(kb, (10.1, 10, 10), 3)

        self.assertEqual(
            kb.get_target_estimates()[0]["motion_status"],
            "stationary",
        )

    def test_moving_target_classification(self):
        kb = KnowledgeBase()
        self.add_beacon(kb, (10, 10, 10), 1)
        self.add_beacon(kb, (12, 10, 10), 2)
        self.add_beacon(kb, (14, 10, 10), 3)

        self.assertEqual(
            kb.get_target_estimates()[0]["motion_status"],
            "moving",
        )

    def test_stale_track_removal(self):
        kb = KnowledgeBase(max_track_age=5)
        self.add_beacon(kb, (10, 10, 10), 1)

        removed = kb.remove_stale_tracks(10)

        self.assertEqual(removed, 1)
        self.assertEqual(len(kb.get_target_estimates()), 0)


if __name__ == "__main__":
    unittest.main()
