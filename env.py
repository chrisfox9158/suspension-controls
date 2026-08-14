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

    def _derivatives(self, state: np.ndarray, u: float, road: float) -> np.ndarray:
        x1, x2, x3, x4 = state
        dx1 = x2
        dx2 = (1 / self.m_s) * (u - self.k_s * (x1 - x3) - self.c_s * (x2 - x4))
        dx3 = x4
        dx4 = (1 / self.m_u) * (-(u - self.k_s * (x1 - x3) - self.c_s * (x2 - x4)) - self.k_t * (x3 - road))
        return np.array([dx1, dx2, dx3, dx4])
    