import unittest
import torch
from motionx.coefficients import CoefficientField, coefficient_representation, assemble_log_coefficients, boundary_values

class RepresentationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
    def test_exposure_integral(self):
        mean = torch.rand(2, 3, 5, 7, dtype=torch.float64) + .1
        durations = torch.softmax(torch.randn(2, 8, 5, 7, dtype=torch.float64), 1)
        logits = torch.randn(2, 3, 8, 4, 5, 7, dtype=torch.float64)
        field = coefficient_representation(mean, durations, logits)
        self.assertTrue(torch.allclose(field.interval(0., 1.)[:, 0], mean, atol=1e-12, rtol=1e-12))
        self.assertTrue(torch.allclose(field.cumulative(1.)[:, 0], mean, atol=1e-12, rtol=1e-12))
    def test_coefficient_offset_invariance(self):
        mean = torch.rand(1, 3, 4, 4, dtype=torch.float64)
        durations = torch.softmax(torch.randn(1, 8, 4, 4, dtype=torch.float64), 1)
        logits = torch.randn(1, 3, 8, 4, 4, 4, dtype=torch.float64)
        first = coefficient_representation(mean, durations, logits)
        second = coefficient_representation(mean, durations, logits + 20.)
        self.assertTrue(torch.allclose(first.sharp(.5), second.sharp(.5), atol=1e-12, rtol=1e-12))
    def test_head_gradients(self):
        head = CoefficientField(16, segments=8, width=8)
        with torch.no_grad():
            head.coefficient_head.weight.normal_(std=.02)
        features = torch.randn(1, 16, 4, 4, requires_grad=True)
        blurry = torch.rand(1, 3, 16, 16)
        reference = torch.rand_like(blurry, requires_grad=True)
        field = head(features, blurry, reference)
        loss = field.sharp(.5).square().mean() + field.interval(.1, .9).mean()
        loss.backward()
        self.assertIsNotNone(features.grad)
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertGreater(float(features.grad.abs().sum()), 0.)
        self.assertIsNotNone(head.coefficient_head.weight.grad)
    def test_shared_endpoint_option(self):
        values = torch.randn(1, 3, 25, 2, 2, dtype=torch.float64)
        coefficients = assemble_log_coefficients(values, 8, 'shared_endpoints')
        durations = torch.softmax(torch.randn(1, 8, 2, 2, dtype=torch.float64), 1)
        field = coefficient_representation(torch.ones(1, 3, 2, 2, dtype=torch.float64), durations, coefficients)
        left, right = boundary_values(field)
        self.assertTrue(torch.allclose(left, right, atol=1e-12, rtol=1e-12))

if __name__ == '__main__':
    unittest.main()
