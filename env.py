import numpy as np
from config import PLANT_SPECS
from dataclasses import dataclass

class Env:
    def __init__(self, road):
        self.m_s = PLANT_SPECS["m_s"]
        self.m_u = PLANT_SPECS["m_u"]
        self.k_s = PLANT_SPECS["k_s"]
        self.c_s = PLANT_SPECS["c_s"]
        self.k_t = PLANT_SPECS["k_t"]

        self.dt = 0.001
        self.state = np.zeros(4)
        self.step_idx = 0
        self.x_r = None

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
        return new_state, k1

    def step(self, u):
        x_r = self.x_r[self.step_idx]
        x_r_next = self.x_r[self.step_idx + 1]

        new_state, k1 = self._rk4_step(self.state, u, x_r, x_r_next)
        self.state = new_state

        self.step_idx += 1
        done = self.step_idx >= len(self.x_r) - 1
        info = self._build_info(k1, x_r, u, done)

        return self.state, info

    def _build_info(self, k1, x_r, u, done):
        return StepInfo(
            sprung_accel = float(k1[1]),
            tire_deflection = float(self.state[2] - x_r),
            road_state = x_r,
            control_force = u,
            done = done
        )

    def reset(self, road):
        self.x_r = road
        self.step_idx = 0
        self.state = np.zeros(4)
        return self.state

@dataclass
class StepInfo:
    sprung_accel: float
    tire_deflection: float
    road_state: float
    control_force: float
    done: bool