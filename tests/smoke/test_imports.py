import gymnasium
import numpy
import pygame
import torch
from stable_baselines3 import PPO

import apexrl


def test_project_imports():
    assert apexrl.__version__ == "0.1.0"


def test_core_dependencies_import():
    assert numpy.__version__
    assert gymnasium.__version__
    assert pygame.__version__
    assert torch.__version__
    assert PPO is not None
