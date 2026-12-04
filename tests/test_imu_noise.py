import unittest
import numpy as np
from g1_sim.imu_noise import ImuNoise


class ImuNoiseTest(unittest.TestCase):
    def test_same_seed_reproducible_and_other_seed_differs(self):
        a, b, c = ImuNoise('moderate', 17), ImuNoise('moderate', 17), ImuNoise('moderate', 18)
        first = [a.sample([1, 2, 3], [0, 0, 9.81]) for _ in range(10)]
        second = [b.sample([1, 2, 3], [0, 0, 9.81]) for _ in range(10)]
        third = [c.sample([1, 2, 3], [0, 0, 9.81]) for _ in range(10)]
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, third))

    def test_profile_statistics_and_none(self):
        zero = ImuNoise('none', 17)
        gyro, acc = zero.sample([1, 2, 3], [4, 5, 6])
        np.testing.assert_array_equal(gyro, [1, 2, 3])
        np.testing.assert_array_equal(acc, [4, 5, 6])
        model = ImuNoise('moderate', 17)
        samples = [model.sample([0, 0, 0], [0, 0, 0]) for _ in range(10000)]
        data = np.asarray(samples)
        self.assertTrue(.0095 < np.std(data[:, 0, :]) < .0105)
        self.assertTrue(.095 < np.std(data[:, 1, :]) < .105)
        self.assertLess(abs(np.mean(data[:, 0, :])), .0003)
        self.assertLess(abs(np.mean(data[:, 1, :])), .003)

    def test_invalid_input(self):
        for args in [('bad', 1), ('none', -1), ('none', 4294967296), ('none', True), ('none', 3.5)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                ImuNoise(*args)
        with self.assertRaises(ValueError):
            ImuNoise().sample([float('nan'), 0, 0], [0, 0, 0])
