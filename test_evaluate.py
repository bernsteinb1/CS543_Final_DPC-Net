import unittest

import torch

from evaluate import direct_poses, integrate, metrics

class EvaluationTest(unittest.TestCase):
    def test_linear_drift(self):
        steps = torch.eye(4, dtype=torch.double).repeat(200, 1, 1)
        steps[:, 0, 3] = 1
        truth = integrate(steps)
        steps[:, 0, 3] = 1.01
        mean, cumulative, segments = metrics(truth, integrate(steps))
        self.assertAlmostEqual(mean[0].item(), 1.005)
        self.assertAlmostEqual(cumulative[-1, 0].item(), 201)
        self.assertEqual([s[1] for s in segments], [101, 1])
        for _, _, percent, rotation in segments:
            self.assertAlmostEqual(percent, 1)
            self.assertEqual(rotation, 0)

    def test_direct_correction(self):
        steps = torch.eye(4, dtype=torch.double).repeat(9, 1, 1)
        steps[:, 0, 3] = 1
        keyframes = integrate(steps)[::4]
        predictions = torch.zeros(2, 6, dtype=torch.double)
        torch.testing.assert_close(direct_poses(keyframes, predictions), keyframes)
        predictions[:, 0] = 0.5
        corrected = direct_poses(keyframes, predictions)
        self.assertEqual(corrected[:, 0, 3].tolist(), [0, 4.5, 9])

    def test_keyframe_distance_includes_intermediate_motion(self):
        poses = torch.eye(4, dtype=torch.double).repeat(4, 1, 1)
        poses[1, 0, 3] = 55  # 110 m out and back, zero endpoint displacement
        mean, cumulative, segments = metrics(poses, poses[::2], stride=2)
        self.assertEqual(segments, [(100, 1, 0, 0)])
        self.assertEqual(len(cumulative), 1)
        self.assertEqual(mean.tolist(), [0, 0])
