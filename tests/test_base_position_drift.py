# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the anchored base-position drift reward and observations."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from robinion_gym.tasks.velocity.mdp.commands.velocity_command import (
    PlanarPositionReference,
    UniformLevelVelocityCommand,
)
from robinion_gym.tasks.velocity.mdp.observations import base_ang_pos, base_lin_pos
from robinion_gym.tasks.velocity.mdp.rewards import base_position_drift_l1


class _CommandManager:
    def __init__(self, term):
        self._term = term

    def get_term(self, name: str):
        assert name == "base_velocity"
        return self._term


class _EventManager:
    def __init__(self, mask: torch.Tensor):
        self._mask = mask

    def get_term_cfg(self, name: str):
        assert name == "push_robot"
        return SimpleNamespace(func=SimpleNamespace(recovery_mask=self._mask))


def _make_reference() -> PlanarPositionReference:
    reference = PlanarPositionReference(num_envs=1, device=torch.device("cpu"))
    reference.anchor(
        torch.tensor([0]),
        root_pos_w=torch.tensor([[1.0, 2.0]]),
        root_yaw=torch.tensor([0.0]),
    )
    return reference


def test_reference_integrates_the_commanded_body_velocity():
    reference = _make_reference()
    reference.integrate(
        command_xy_b=torch.tensor([[0.4, 0.2]]),
        root_yaw=torch.tensor([0.0]),
        dt=0.5,
    )
    torch.testing.assert_close(reference.reference_pos_w, torch.tensor([[1.2, 2.1]]))
    torch.testing.assert_close(
        reference.error_b(torch.tensor([[1.1, 2.0]])),
        torch.tensor([[0.1, 0.1]]),
    )


def test_reference_error_is_in_the_anchor_heading_frame():
    reference = PlanarPositionReference(num_envs=1, device=torch.device("cpu"))
    reference.anchor(
        torch.tensor([0]),
        root_pos_w=torch.tensor([[0.0, 0.0]]),
        root_yaw=torch.tensor([torch.pi / 2]),
    )
    reference.reference_pos_w[:] = torch.tensor([[1.0, 0.0]])

    # A one-metre reference error along world +x is along -y in the 90-degree anchor frame.
    torch.testing.assert_close(
        reference.error_b(torch.tensor([[0.0, 0.0]])),
        torch.tensor([[0.0, -1.0]]),
        atol=1.0e-6,
        rtol=0.0,
    )


def test_reference_reports_zero_before_it_is_anchored():
    reference = PlanarPositionReference(num_envs=1, device=torch.device("cpu"))
    torch.testing.assert_close(
        reference.error_b(torch.tensor([[3.0, 4.0]])),
        torch.zeros(1, 2),
    )


def test_reanchoring_clears_the_accumulated_error():
    reference = _make_reference()
    reference.integrate(
        command_xy_b=torch.tensor([[0.4, 0.0]]),
        root_yaw=torch.tensor([0.0]),
        dt=1.0,
    )
    root_pos = torch.tensor([[1.3, 2.0]])
    assert torch.linalg.norm(reference.error_b(root_pos)) > 0.0

    reference.anchor(torch.tensor([0]), root_pos, torch.tensor([0.0]))
    torch.testing.assert_close(reference.error_b(root_pos), torch.zeros(1, 2))


def test_position_filter_smooths_the_error_and_can_be_held():
    reference = _make_reference()
    root_pos = torch.tensor([[1.1, 2.0]])
    raw_error = reference.error_b(root_pos)

    reference.update_filter(root_pos, alpha=0.1)
    torch.testing.assert_close(reference.filtered_error_b, 0.1 * raw_error)
    for _ in range(100):
        reference.update_filter(root_pos, alpha=0.1)
    torch.testing.assert_close(reference.filtered_error_b, raw_error, atol=1.0e-4, rtol=0.0)

    held = reference.filtered_error_b.clone()
    reference.update_filter(
        root_pos + torch.tensor([[1.0, 1.0]]),
        alpha=0.1,
        hold_mask=torch.tensor([True]),
    )
    torch.testing.assert_close(reference.filtered_error_b, held)


def test_shift_removes_the_push_displacement_but_keeps_the_pre_push_error():
    reference = _make_reference()
    root_start = torch.tensor([[1.1, 2.0]])
    pre_push_error = reference.error_b(root_start)

    # A push moves the base; shifting the reference by that displacement restores the old error.
    root_end = root_start + torch.tensor([[0.1, -0.05]])
    reference.shift(torch.tensor([0]), root_end - root_start)
    torch.testing.assert_close(reference.error_b(root_end), pre_push_error)


def _make_command_term(mask: torch.Tensor):
    env = SimpleNamespace(
        num_envs=1,
        device=torch.device("cpu"),
        step_dt=0.005,
        event_manager=_EventManager(mask),
    )
    root_pos_w = torch.tensor([[1.0, 2.0]])
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=root_pos_w),
            heading_w=SimpleNamespace(torch=torch.tensor([0.0])),
        )
    )
    term = object.__new__(UniformLevelVelocityCommand)
    term.robot = robot
    term.cfg = SimpleNamespace(
        push_event_name="push_robot",
        position_filter_time_constant=1.0,
    )
    term.vel_command_b = torch.zeros(1, 3)
    term._position_reference = PlanarPositionReference(1, torch.device("cpu"))
    term._position_reference.anchor(torch.tensor([0]), root_pos_w, torch.tensor([0.0]))
    term._push_start_pos_w = torch.zeros(1, 2)
    term._last_root_pos_w = root_pos_w.clone()
    term._was_in_recovery = torch.zeros(1, dtype=torch.bool)
    term._env = env
    return term, root_pos_w, mask


def test_push_recovery_freezes_then_offsets_the_reference():
    mask = torch.tensor([False])
    term, root_pos_w, mask = _make_command_term(mask)
    reference_before_push = term._position_reference.reference_pos_w.clone()

    # Push starts: the base is displaced while the reference and filter stay put.
    root_pos_w.copy_(torch.tensor([[1.1, 1.95]]))
    mask.fill_(True)
    term._update_position_reference()
    torch.testing.assert_close(term._position_reference.reference_pos_w, reference_before_push)
    torch.testing.assert_close(term._position_reference.filtered_error_b, torch.zeros(1, 2))

    # Still inside the window: another displacement does not move the reference.
    root_pos_w.copy_(torch.tensor([[1.12, 1.95]]))
    term._update_position_reference()
    torch.testing.assert_close(term._position_reference.reference_pos_w, reference_before_push)

    # Window ends: the reference is shifted by the total displacement, so the pre-push error
    # (zero here) is restored and the push is not charged.
    root_pos_w.copy_(torch.tensor([[1.15, 1.95]]))
    mask.fill_(False)
    term._update_position_reference()
    torch.testing.assert_close(term._position_reference.reference_pos_w, root_pos_w)
    torch.testing.assert_close(term.position_error_b, torch.zeros(1, 2))


def _make_env(
    error: torch.Tensor,
    yaw_error: torch.Tensor,
    mask: torch.Tensor | None = None,
    filtered_error: torch.Tensor | None = None,
):
    term = SimpleNamespace(
        position_error_b=error,
        filtered_position_error_b=error if filtered_error is None else filtered_error,
        yaw_error=yaw_error,
    )
    env = SimpleNamespace(
        num_envs=error.shape[0],
        device=error.device,
        command_manager=_CommandManager(term),
    )
    if mask is not None:
        env.event_manager = _EventManager(mask)
    return env


def test_reward_is_the_l1_distance_with_an_optional_deadband():
    env = _make_env(
        error=torch.tensor([[0.1, -0.2]]),
        yaw_error=torch.zeros(1),
    )
    torch.testing.assert_close(
        base_position_drift_l1(env, "base_velocity", deadband=0.05),
        torch.tensor([0.25]),
    )


def test_reward_uses_the_low_pass_filtered_error():
    env = _make_env(
        error=torch.tensor([[10.0, 10.0]]),
        yaw_error=torch.zeros(1),
        filtered_error=torch.tensor([[0.1, -0.2]]),
    )
    torch.testing.assert_close(
        base_position_drift_l1(env, "base_velocity"),
        torch.tensor([0.3]),
    )


def test_reward_is_gated_by_the_push_recovery_mask():
    env = _make_env(
        error=torch.tensor([[0.1, -0.2]]),
        yaw_error=torch.zeros(1),
        mask=torch.tensor([True]),
    )
    torch.testing.assert_close(
        base_position_drift_l1(env, "base_velocity", push_event_name="push_robot"),
        torch.tensor([0.0]),
    )


def test_observations_expose_the_filtered_error_and_anchored_yaw():
    env = _make_env(
        error=torch.tensor([[10.0, 10.0]]),
        yaw_error=torch.tensor([0.3]),
        filtered_error=torch.tensor([[0.1, -0.2]]),
    )
    torch.testing.assert_close(base_lin_pos(env, "base_velocity"), torch.tensor([[0.1, -0.2]]))
    torch.testing.assert_close(base_ang_pos(env, "base_velocity"), torch.tensor([[0.3]]))
