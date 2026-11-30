# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

__all__ = [
    # custom commands
    "GaitModeCommand",
    "GaitModeCommandCfg",
    "UniformLevelVelocityCommand",
    "UniformLevelVelocityCommandCfg",
    # custom observations
    "base_lin_pos",
    "base_ang_pos",
    "gait_phase",
    # custom events
    "reset_non_finite_envs",
    "override_joint_pos_limits",
    "randomize_foot_contact",
    "randomize_bam_actuator",
    "push_robot_by_force",
    # custom curriculums
    "push_velocity_range_ramp",
    # custom terminations
    "leg_leg_contact",
    # custom rewards
    "joint_pos_target_l2",
    "joint_deviation_l1_gated",
    "joint_deviation_l2",
    "joint_vel_l2_gated",
    "feet_slide_gated",
    "base_height_l1",
    "base_rp_l1",
    "stand_still_drift",
    "straight_line_drift",
    "straight_line_yaw_drift",
    "commanded_speed_tracking",
    "base_position_drift_l1",
    "stand_init_pose_l1",
    "stand_feet_air",
    "feet_gait",
    "feet_stance",
    "feet_step_length",
    "arm_swing_gait",
    "feet_clearance",
    "feet_flat",
    "feet_flat_contact",
    "feet_yaw_diff",
    "feet_yaw_mean",
    "feet_yaw_l1",
    "feet_distance",
    "feet_ahead_of_base",
]

# Forward stable MDP terms lazily, then override with environment-specific terms below.
from isaaclab.envs.mdp import *  # noqa: F401, F403

from isaaclab_tasks.core.velocity.mdp.rewards import *  # noqa: F401, F403

from .commands import (
    GaitModeCommand,
    GaitModeCommandCfg,
    UniformLevelVelocityCommand,
    UniformLevelVelocityCommandCfg,
)
from .curriculums import push_velocity_range_ramp
from .events import (
    override_joint_pos_limits,
    push_robot_by_force,
    randomize_bam_actuator,
    randomize_foot_contact,
    reset_non_finite_envs,
)
from .observations import base_ang_pos, base_lin_pos, gait_phase
from .rewards import (
    arm_swing_gait,
    base_height_l1,
    base_position_drift_l1,
    base_rp_l1,
    commanded_speed_tracking,
    feet_ahead_of_base,
    feet_clearance,
    feet_distance,
    feet_flat,
    feet_flat_contact,
    feet_gait,
    feet_slide_gated,
    feet_stance,
    feet_step_length,
    feet_yaw_diff,
    feet_yaw_l1,
    feet_yaw_mean,
    joint_deviation_l1_gated,
    joint_deviation_l2,
    joint_pos_target_l2,
    joint_vel_l2_gated,
    stand_feet_air,
    stand_init_pose_l1,
    stand_still_drift,
    straight_line_drift,
    straight_line_yaw_drift,
)
from .terminations import leg_leg_contact
