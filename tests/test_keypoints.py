import unittest
from types import SimpleNamespace

import numpy as np

from src.keypoints import adjust_landmarks, extract_keypoints


class TestKeypoints(unittest.TestCase):
    def test_adjust_landmarks_centers_around_origin(self):
        arr = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 9.0])
        centered = adjust_landmarks(arr, arr[:3])
        np.testing.assert_allclose(centered, [0.0, 0.0, 0.0, 3.0, 4.0, 6.0])

    def test_extract_keypoints_missing_landmarks_returns_zeros(self):
        empty_results = SimpleNamespace(
            pose_landmarks=None,
            left_hand_landmarks=None,
            right_hand_landmarks=None,
        )
        pose, lh, rh = extract_keypoints(empty_results)
        self.assertEqual(pose.shape, (99,))
        self.assertEqual(lh.shape, (63,))
        self.assertEqual(rh.shape, (63,))
        self.assertEqual(np.count_nonzero(pose), 0)
        self.assertEqual(np.count_nonzero(lh), 0)
        self.assertEqual(np.count_nonzero(rh), 0)

    def test_extract_keypoints_centers_pose_and_hands(self):
        def make_landmarks(n, base):
            return SimpleNamespace(
                landmark=[SimpleNamespace(x=base + i, y=base + i * 2, z=base + i * 3) for i in range(n)]
            )

        results = SimpleNamespace(
            pose_landmarks=make_landmarks(33, 1.0),
            left_hand_landmarks=make_landmarks(21, 5.0),
            right_hand_landmarks=make_landmarks(21, 10.0),
        )
        pose, lh, rh = extract_keypoints(results)
        self.assertEqual(pose.shape, (99,))
        self.assertEqual(lh.shape, (63,))
        self.assertEqual(rh.shape, (63,))
        np.testing.assert_allclose(pose[:3], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(lh[:3], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(rh[:3], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(pose[3:6], [1.0, 2.0, 3.0])


if __name__ == '__main__':
    unittest.main()
