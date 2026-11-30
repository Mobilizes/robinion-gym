# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands.velocity_command import UniformLevelVelocityCommand


def base_lin_pos(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Anchored planar position error of the base in the command reference frame.

    The velocity command term integrates the commanded body velocity into a reference anchored
    at episode reset, freezes it during push recovery, and shifts it by the push displacement when
    the window ends. It low-pass filters the difference between that reference and the actual base
    position. This observation is the filtered
    ``reference - actual`` error expressed in the anchor heading frame, so it is zero when the
    robot followed the command and grows with accumulated translational drift.

    This is a privileged critic observation: the actor does not receive it, so the policy cannot
    condition on the accumulated error, but the value function can predict the position-drift
    reward.

    Args:
        env: The environment instance.
        command_name: Name of the velocity command term that owns the position reference.

    Returns:
        The planar position error. Shape is ``(num_envs, 2)``.
    """
    command_term = cast("UniformLevelVelocityCommand", env.command_manager.get_term(command_name))
    return command_term.filtered_position_error_b


def base_ang_pos(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Anchored yaw displacement of the base since the command reference was anchored.

    The value is wrapped to ``(-pi, pi)`` and is zero at the anchor. It is a privileged critic
    observation, like :func:`base_lin_pos`.

    Args:
        env: The environment instance.
        command_name: Name of the velocity command term that owns the position reference.

    Returns:
        The anchored yaw displacement. Shape is ``(num_envs, 1)``.
    """
    command_term = cast("UniformLevelVelocityCommand", env.command_manager.get_term(command_name))
    return command_term.yaw_error.unsqueeze(-1)


def gait_phase(
    env: ManagerBasedRLEnv, period: float, offset: list[float] | None = None
) -> torch.Tensor:
    """Sinusoidal gait phase observation for each offset.

    Returns ``sin`` and ``cos`` of the normalized phase for every offset, concatenated along the
    last dimension, so a policy can observe where it is within the gait cycle.
    """
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.long
        )

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    offset = offset if offset is not None else [0.0]
    out = []
    for off in offset:
        p = (global_phase + off) % 1.0
        out.append(torch.sin(p * torch.pi * 2.0))
        out.append(torch.cos(p * torch.pi * 2.0))
    return torch.stack(out, dim=-1)
