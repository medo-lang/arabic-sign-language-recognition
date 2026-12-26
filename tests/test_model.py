import unittest

import numpy as np
import torch

from src.model import SignBiLSTM, load_karsl_labels, load_model, predict_probabilities


class TestModel(unittest.TestCase):
    def test_load_karsl_labels_returns_100_classes(self):
        ids, ar, en = load_karsl_labels()
        self.assertEqual(len(ids), 100)
        self.assertEqual(len(ar), 100)
        self.assertEqual(len(en), 100)
        self.assertEqual(int(ids[0]), 71)
        self.assertEqual(ar[0], 'هيكل عظمي')
        self.assertEqual(en[0], 'Skeleton')

    def test_sign_bilstm_architecture_and_parameter_count(self):
        net = SignBiLSTM(num_classes=100)
        total_params = sum(p.numel() for p in net.parameters())
        self.assertEqual(total_params, 255748)
        out = net(torch.zeros((2, 48, 225), dtype=torch.float32))
        self.assertEqual(tuple(out.shape), (2, 100))

    def test_loaded_model_predict_probabilities_sum_to_one(self):
        net = load_model()
        probs = predict_probabilities(net, np.zeros((1, 48, 225), dtype=np.float32))
        self.assertEqual(probs.shape, (1, 100))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)


if __name__ == '__main__':
    unittest.main()
