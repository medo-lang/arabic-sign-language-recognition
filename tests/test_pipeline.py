import os
import unittest

import numpy as np

from src.model import ROOT_DIR
from src.pipeline import pad_sequence, run_full_analysis


class TestPipeline(unittest.TestCase):
    def test_pad_sequence_pads_short_sequences_with_last_frame(self):
        seq = np.array([[1.0] * 225, [2.0] * 225], dtype=np.float32)
        padded = pad_sequence(seq, target_frames=48)
        self.assertEqual(padded.shape, (48, 225))
        np.testing.assert_allclose(padded[0], 1.0)
        np.testing.assert_allclose(padded[1], 2.0)
        np.testing.assert_allclose(padded[-1], 2.0)

    def test_pad_sequence_truncates_long_sequences(self):
        seq = np.arange(60 * 225, dtype=np.float32).reshape(60, 225)
        trimmed = pad_sequence(seq, target_frames=48)
        self.assertEqual(trimmed.shape, (48, 225))
        np.testing.assert_allclose(trimmed[-1], seq[47])

    def test_pad_sequence_rejects_empty(self):
        with self.assertRaises(ValueError):
            pad_sequence(np.empty((0, 225), dtype=np.float32))

    def test_run_full_analysis_on_sample_video(self):
        sample = os.path.join(ROOT_DIR, 'samples', 'skel.mp4')
        result = run_full_analysis(sample)
        self.assertEqual(result['frames'], 48)
        self.assertEqual(len(result['predictions']), 3)
        self.assertEqual(result['predictions'][0]['word'], 'هيكل عظمي')
        self.assertGreater(result['predictions'][0]['prob'], 0.8)
        self.assertTrue(result['preview_image'].startswith('data:image/jpeg;base64,'))


if __name__ == '__main__':
    unittest.main()
