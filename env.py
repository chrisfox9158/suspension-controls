import numpy as np
from config import PLANT_SPECS

class Env:
    def __init__(self):
        self.m_s = PLANT_SPECS["m_s"]
        self.m_u = PLANT_SPECS["m_u"]
        self.k_s = PLANT_SPECS["k_s"]
        self.c_s = PLANT_SPECS["c_s"]
        self.k_t = PLANT_SPECS["k_t"]

        self.dt = 0.001
        self.state = []

    def _derivatives(self, state: np.ndarray, u: float, x_r: float) -> np.ndarray:
        x1, x2, x3, x4 = state
        dx1 = x2
        dx2 = (1 / self.m_s) * (u - self.k_s * (x1 - x3) - self.c_s * (x2 - x4))
        dx3 = x4
        dx4 = (1 / self.m_u) * (-(u - self.k_s * (x1 - x3) - self.c_s * (x2 - x4)) - self.k_t * (x3 - x_r))
        return np.array([dx1, dx2, dx3, dx4])

    def _rk4_step(self, state, u, x_r, x_r_next):
        x_r_mid = (x_r + x_r_next) / 2

        s1 = state
        k1 = self._derivatives(s1, u, x_r)

        s2 = state + (self.dt / 2) * k1
        k2 = self._derivatives(s2, u, x_r_mid)

        s3 = state + (self.dt / 2) * k2
        k3 = self._derivatives(s3, u, x_r_mid)

        s4 = state + self.dt * k3
        k4 = self._derivatives(s4, u, x_r_next)

        new_state = state + (self.dt / 6) * (k1 + (2 * k2) + (2 * k3) + k4)
        return new_state