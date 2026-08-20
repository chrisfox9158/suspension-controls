from env import Env
import numpy as np
import pytest

@pytest.fixture
def env():
    return Env()

def random_road(length):
    rng = np.random.default_rng(0)
    road = rng.random(length)
    return road

def test_zero_consistency(env):
    state = np.zeros(4)
    u = 0
    x_r, x_r_next = 0, 0

    new_state, k1 = env._rk4_step(state, u, x_r, x_r_next)
    assert np.array_equal(new_state, np.zeros(4))

def test_basic_decay(env):
    state = np.array([0.01, 0, 0, 0])
    u = 0
    x_r, x_r_next = 0, 0

    history = []
    for i in range(7500):
        new_state, k1 = env._rk4_step(state, u, x_r, x_r_next)
        state = new_state
        x1, _, _, _ = state
        history.append(x1)

    assert np.all(np.abs(history) < 0.1)

    early_peak = np.max(np.abs(history[:1000]))
    late_peak = np.max(np.abs(history[-1000:]))
    assert late_peak < early_peak * 0.5

def test_reset(env):
    road = random_road(2000)
    clear_road = env.reset(road)
    assert np.all(clear_road == np.zeros(4))

def test_step_idx(env):
    road = random_road(100)
    env.reset(road)
    old_step = 0
    for i in range(3):
        old_step = env.step_idx
        env.step(0)
        assert env.step_idx == old_step + 1

def test_done(env):
    road = random_road(10)
    env.reset(road)
    last = len(road) - 2
    for i in range(last + 1):
        state, info = env.step(0)
        check = False if i < last else True
        assert info.done == check