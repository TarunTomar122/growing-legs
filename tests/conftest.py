import numpy as np
import pytest

from policy_codec.envs import make_env


@pytest.fixture(scope="session")
def ant_env():
    return make_env("ant", body_seed=None, program_seed=11)


@pytest.fixture(scope="session")
def hopper_env():
    return make_env("hopper", body_seed=None, program_seed=12)


@pytest.fixture(scope="session")
def envs(ant_env, hopper_env):
    return {"ant": ant_env, "hopper": hopper_env}


@pytest.fixture
def rng():
    return np.random.default_rng(0)
