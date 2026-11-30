# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .velocity_command import UniformLevelVelocityCommand


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for the level-based uniform velocity command generator."""

    class_type: type["UniformLevelVelocityCommand"] | str = "{DIR}.velocity_command:UniformLevelVelocityCommand"

    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING
    """The velocity command ranges at the maximum level (level 1)."""

    gait_command_name: str | None = None
    """Name of the binary stand/walk command term.

    When set, the velocity command is zeroed for environments in stand mode (``gait_mode == 0``).
    """

    push_event_name: str | None = None
    """Name of the push event whose recovery mask re-anchors the planar position reference.

    The reference used by :func:`~robinion_gym.tasks.velocity.mdp.rewards.base_position_drift_l1`
    is frozen while the push-recovery mask is active and shifted by the base displacement when the
    window ends, so a shove is not accumulated as commanded-position drift while accumulated
    pre-push drift is preserved. When ``None``, the reference is only anchored on reset.
    """

    position_filter_time_constant: float = 1.0
    """Time constant (s) of the low-pass filter on the planar position error.

    Must be well above the gait period so the per-step base oscillation is averaged out; around
    1 s works for the 0.4 s gait clock. The filtered error feeds the position-drift reward and the
    privileged critic observations.
    """

    good_err_threshold: float = 0.15
    """The linear velocity tracking error (in m/s) below which tracking is considered good."""

    level_step: float = 0.05
    """The amount by which the level changes after each command period."""

    initial_level: float = 0.0
    """Command-range level at environment construction, in ``[0, 1]``.

    The level is runtime state and is not stored in the RSL-RL checkpoint, so a resumed run
    otherwise restarts at level 0 and spends hundreds of seconds re-ramping the command range.
    Set this to 1.0 when fine-tuning a policy that should immediately train at the play-mode
    ``limit_ranges``.
    """
