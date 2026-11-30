# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the straight-line drift penalties."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from isaaclab.managers import SceneEntityCfg

from robinion_gym.tasks.velocity.mdp.rewards import (
    straight_line_drift,
    straight_line_yaw_drift,
)


class _CommandManager:
    def __init__(self, command: torch.Tensor):
        self._command = command

    def get_command(self, name: str) -> torch.Tensor:
        assert name == "base_velocity"
        return self._command


class _Scene(dict):
    def __init__(self, asset):
        super().__init__(robot=asset)


def _make_term(
    command: torch.Tensor,
    term_type=straight_line_drift,
    lateral_velocity: float = 0.0,
    yaw_velocity: float = 0.0,
):
    asset = SimpleNamespace(
        data=SimpleNamespace(
            root_lin_vel_b=SimpleNamespace(torch=torch.tensor([[0.3, lateral_velocity, 0.0]])),
            root_ang_vel_b=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, yaw_velocity]])),
        )
    )
    env = SimpleNamespace(
        num_envs=1,
        device=torch.device("cpu"),
        step_dt=0.005,
        scene=_Scene(asset),
        command_manager=_CommandManager(command),
    )
    cfg = SimpleNamespace(params={"asset_cfg": SceneEntityCfg("robot")})
    return term_type(cfg, env), env


def _run(term, env, steps: int = 1000):
    value = None
    for _ in range(steps):
        value = term(
            env,
            command_name="base_velocity",
            asset_cfg=SceneEntityCfg("robot"),
            time_constant=1.0,
        )
    return value


def test_lateral_velocity_is_filtered_for_straight_commands():
    term, env = _make_term(
        command=torch.tensor([[0.4, 0.0, 0.0]]),
        lateral_velocity=0.05,
        yaw_velocity=0.08,
    )
    value = _run(term, env)
    assert torch.isclose(value, torch.tensor([0.05]), atol=3.0e-3)

    term.reset()
    value = _run(term, env, steps=1)
    assert torch.allclose(value, torch.tensor([0.0]), atol=1.0e-3)


def test_yaw_rate_is_filtered_for_straight_commands():
    term, env = _make_term(
        command=torch.tensor([[0.4, 0.0, 0.0]]),
        term_type=straight_line_yaw_drift,
        lateral_velocity=0.05,
        yaw_velocity=0.08,
    )
    value = _run(term, env)
    assert torch.isclose(value, torch.tensor([0.08]), atol=3.0e-3)

    term.reset()
    value = _run(term, env, steps=1)
    assert torch.allclose(value, torch.tensor([0.0]), atol=1.0e-3)


def test_yaw_penalty_tracks_the_command_during_a_slow_turn():
    """A commanded yaw rate is not drift, even when it is inside the straight-travel gate."""
    term, env = _make_term(
        command=torch.tensor([[0.4, 0.0, 0.04]]),
        term_type=straight_line_yaw_drift,
        yaw_velocity=0.04,
    )
    value = _run(term, env)
    assert torch.allclose(value, torch.tensor([0.0]), atol=3.0e-3)


def test_penalties_are_inactive_for_sideways_and_standing_commands():
    for command in (
        torch.tensor([[0.4, 0.1, 0.0]]),  # diagonal / sideways travel
        torch.tensor([[0.4, 0.0, 0.2]]),  # turning command
        torch.tensor([[0.0, 0.0, 0.0]]),  # stand or walk in place
    ):
        for term_type in (straight_line_drift, straight_line_yaw_drift):
            term, env = _make_term(
                command=command,
                term_type=term_type,
                lateral_velocity=0.05,
                yaw_velocity=0.08,
            )
            value = _run(term, env, steps=1)
            assert torch.isclose(value, torch.tensor([0.0]))
