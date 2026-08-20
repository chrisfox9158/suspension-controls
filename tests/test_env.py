from env import Env
import numpy as np
import pytest

@pytest.fixture
def env():
    return Env()
 
def test_zero_consistency(env):
    state = np.zeros(4)
    u = 0
    x_r, x_r_next = 0, 0

    new_state = env._rk4_step(state, u, x_r, x_r_next)
    assert np.array_equal(new_state, np.zeros(4))

def test_basic_decay(env):
    state = np.array([0.01, 0, 0, 0])
    u = 0
    x_r, x_r_next = 0, 0

    history = []
    for i in range(7500):
        new_state = env._rk4_step(state, u, x_r, x_r_next)
        state = new_state
        x1, _, _, _ = state
        history.append(x1)

    assert np.all(np.abs(history) < 0.1)

    early_peak = np.max(np.abs(history[:1000]))
    late_peak = np.max(np.abs(history[-1000:]))
    assert late_peak < early_peak * 0.5