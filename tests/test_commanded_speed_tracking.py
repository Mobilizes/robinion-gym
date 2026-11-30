# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the filtered commanded-speed penalty."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from isaaclab.managers import SceneEntityCfg

from robinion_gym.tasks.velocity.mdp.rewards import commanded_speed_tracking


class _CommandManager:
    def __init__(self, command: torch.Tensor):
        self._command = command

    def get_command(self, name: str) -> torch.Tensor:
        assert name == "base_velocity"
        return self._command


class _Scene(dict):
    def __init__(self, asset):
        super().__init__(robot=asset)


def _make_term(command: torch.Tensor, velocity: tuple[float, float]):
    asset = SimpleNamespace(
        data=SimpleNamespace(root_lin_vel_b=SimpleNamespace(torch=torch.tensor([[velocity[0], velocity[1], 0.0]])))
    )
    env = SimpleNamespace(
        num_envs=1,
        device=torch.device("cpu"),
        step_dt=0.005,
        scene=_Scene(asset),
        command_manager=_CommandManager(command),
    )
    cfg = SimpleNamespace(params={"asset_cfg": SceneEntityCfg("robot")})
    return commanded_speed_tracking(cfg, env), env


def _run(term, env, steps: int = 1000, deadband: float = 0.0):
    value = None
    for _ in range(steps):
        value = term(
            env,
            command_name="base_velocity",
            asset_cfg=SceneEntityCfg("robot"),
            time_constant=1.0,
            deadband=deadband,
        )
    return value


def test_forward_under_speed_is_filtered():
    term, env = _make_term(command=torch.tensor([[0.4, 0.0, 0.0]]), velocity=(0.2, 0.0))
    value = _run(term, env)
    assert torch.isclose(value, torch.tensor([0.2]), atol=3.0e-3)

    term.reset()
    value = _run(term, env, steps=1)
    assert torch.allclose(value, torch.tensor([0.0]), atol=1.0e-3)


def test_over_speed_is_penalized_as_an_absolute_error():
    term, env = _make_term(command=torch.tensor([[0.4, 0.0, 0.0]]), velocity=(0.6, 0.0))
    value = _run(term, env)
    assert torch.isclose(value, torch.tensor([0.2]), atol=3.0e-3)


def test_backward_and_lateral_commands_use_the_projection_along_the_command():
    for command, velocity, expected in (
        (torch.tensor([[-0.4, 0.0, 0.0]]), (-0.2, 0.0), 0.2),
        (torch.tensor([[0.0, 0.3, 0.0]]), (0.0, 0.15), 0.15),
        (torch.tensor([[0.3, 0.3, 0.0]]), (0.2, 0.2), 0.1414),
    ):
        term, env = _make_term(command=command, velocity=velocity)
        value = _run(term, env)
        assert torch.isclose(value, torch.tensor([expected]), atol=3.0e-3)


def test_deadband_ignores_small_speed_errors():
    term, env = _make_term(command=torch.tensor([[0.4, 0.0, 0.0]]), velocity=(0.39, 0.0))
    value = _run(term, env, deadband=0.02)
    assert torch.allclose(value, torch.tensor([0.0]), atol=1.0e-6)


def test_term_is_inactive_for_zero_and_small_commands():
    for command in (
        torch.tensor([[0.0, 0.0, 0.0]]),
        torch.tensor([[0.05, 0.0, 0.0]]),
    ):
        term, env = _make_term(command=command, velocity=(0.0, 0.0))
        value = _run(term, env, steps=1)
        assert torch.isclose(value, torch.tensor([0.0]))
