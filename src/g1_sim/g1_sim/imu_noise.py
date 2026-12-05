"""Seeded additive IMU measurement noise for controlled simulation tests."""
import numpy as np


class ImuNoise:
    # Per-published-sample white Gaussian standard deviations, not noise densities.
    PROFILES = {'none': (0.0, 0.0), 'moderate': (0.01, 0.1)}

    def __init__(self, profile='none', seed=17):
        if profile not in self.PROFILES:
            raise ValueError(f'Unknown IMU noise profile: {profile}')
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 4294967295:
            raise ValueError('IMU noise seed must be an integer in [0, 4294967295]')
        self.profile = profile
        self.seed = int(seed)
        self.gyro_sigma, self.accel_sigma = self.PROFILES[profile]
        self.rng = np.random.default_rng(self.seed)

    def sample(self, gyro, accel):
        gyro = np.asarray(gyro, dtype=float)
        accel = np.asarray(accel, dtype=float)
        if gyro.shape != (3,) or accel.shape != (3,) or not np.isfinite(gyro).all() or not np.isfinite(accel).all():
            raise ValueError('IMU input must contain finite 3-vectors')
        if self.profile == 'none':
            return gyro.copy(), accel.copy()
        return (gyro + self.rng.normal(0.0, self.gyro_sigma, 3),
                accel + self.rng.normal(0.0, self.accel_sigma, 3))
