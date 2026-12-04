# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the merged stand/walk task configuration."""

from robinion_gym.tasks.velocity import mdp
from robinion_gym.tasks.velocity.velocity_env_cfg import (
    RobinionFullRangeEnvCfg,
    RobinionPushRecoveryEnvCfg,
    RobinionVelocityEnvCfg,
    RobinionWalkInPlaceEnvCfg,
)


def test_merged_task_has_stand_walk_mode():
    """One run must expose the stand/walk bit to the commands, actor, critic, and rewards."""
    cfg = RobinionVelocityEnvCfg()

    assert hasattr(cfg.commands, "gait_mode")
    assert cfg.commands.base_velocity.gait_command_name == "gait_mode"
    assert "gait_mode" in cfg.observations.actor.__dict__
    assert "gait_mode" in cfg.observations.critic.__dict__
    for term_name in (
        "rew_stand_init_pose",
        "pen_stand_feet_air",
        "rew_feet_gait",
        "rew_feet_stance",
        "rew_feet_step_length",
        "rew_feet_clearance",
        "rew_arm_swing",
    ):
        term = getattr(cfg.rewards, term_name)
        assert term.params["gait_command_name"] == "gait_mode"

    step_length = cfg.rewards.rew_feet_step_length
    assert step_length.params["command_name"] == "base_velocity"
    assert step_length.params["target_offset"] > 0.0
    assert step_length.params["std"] > 0.0


def test_straight_line_drift_penalties_are_configured():
    """The broad tracking kernels need dedicated penalties for small lateral and yaw errors."""
    cfg = RobinionVelocityEnvCfg()

    for name, func in (
        ("pen_straight_line_drift", mdp.straight_line_drift),
        ("pen_straight_line_yaw_drift", mdp.straight_line_yaw_drift),
    ):
        term = getattr(cfg.rewards, name)
        assert term.func is func
        assert term.weight < 0.0
        assert term.params["command_name"] == "base_velocity"
        assert term.params["push_event_name"] == "push_robot"
        assert term.params["command_threshold"] > 0.0
        # The error is measured relative to the command, so the penalty must not be limited to
        # pure straight commands: those are rare in the sampled command space and left backward
        # travel effectively untrained.
        assert "straight_threshold" not in term.params
        assert "yaw_threshold" not in term.params


def test_full_range_variant_pins_the_play_envelope():
    """A resumed fine-tune should not spend hundreds of seconds re-ramping the command range."""
    cfg = RobinionFullRangeEnvCfg()
    cmd = cfg.commands.base_velocity

    assert cmd.ranges is cmd.limit_ranges
    assert cmd.initial_level == 1.0
    assert cfg.rewards.pen_commanded_speed_error.weight < 0.0


def test_commanded_speed_tracking_is_configured():
    """The speed curriculum must reach the play range, and persistent under-speed must be penalized."""
    cfg = RobinionVelocityEnvCfg()
    term = cfg.rewards.pen_commanded_speed_error

    assert cfg.commands.base_velocity.good_err_threshold >= 0.25
    assert term.func is mdp.commanded_speed_tracking
    assert term.weight < 0.0
    assert term.params["command_name"] == "base_velocity"
    assert term.params["push_event_name"] == "push_robot"
    assert 0.0 < term.params["command_threshold"] < 0.2
    assert 0.0 < term.params["deadband"] < term.params["command_threshold"]


def test_from_scratch_push_curriculum_caps_at_10k_level():
    """From-scratch training needs a long unperturbed window and a cap at the 10k push level."""
    cfg = RobinionVelocityEnvCfg()
    ramp = cfg.curriculum.push_velocity_ramp

    assert ramp.params["start_step"] == 48 * 3000
    assert ramp.params["end_step"] == 48 * 10000
    assert ramp.params["final_range"] == {"x": (-0.2333, 0.2333), "y": (-0.2333, 0.2333)}


def test_push_recovery_cfg_uses_full_commands_and_recovery_gating():
    """The push-recovery fine-tune must train at the play envelope and gate posture terms."""
    cfg = RobinionPushRecoveryEnvCfg()

    assert cfg.curriculum.push_velocity_ramp is None
    assert cfg.commands.base_velocity.ranges == cfg.commands.base_velocity.limit_ranges
    assert cfg.events.push_robot.params["velocity_range"] == {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
    }
    assert cfg.events.push_robot.params["recovery_s"] > 0.0
    for term_name in (
        "rew_stand_still",
        "rew_stand_init_pose",
        "pen_base_position_drift",
        "pen_stand_feet_air",
        "pen_ankle_deviation",
        "pen_ankle_vel",
        "pen_joint_deviation_torso",
        "pen_arm_deviation",
        "pen_arm_wide",
        "pen_feet_slide",
        "pen_feet_distance",
    ):
        term = getattr(cfg.rewards, term_name)
        assert term.params["push_event_name"] == "push_robot"


def test_base_position_drift_is_critic_only():
    """The accumulated position penalty must be visible to the critic, not the actor."""
    cfg = RobinionVelocityEnvCfg()
    term = cfg.rewards.pen_base_position_drift

    assert term.func is mdp.base_position_drift_l1
    assert term.weight < 0.0
    assert term.params["command_name"] == "base_velocity"
    assert term.params["push_event_name"] == "push_robot"
    assert term.params["deadband"] > 0.0
    assert cfg.commands.base_velocity.push_event_name == "push_robot"
    assert cfg.commands.base_velocity.position_filter_time_constant > 0.0

    assert "base_lin_pos" in cfg.observations.critic.__dict__
    assert "base_ang_pos" in cfg.observations.critic.__dict__
    assert "base_lin_pos" not in cfg.observations.actor.__dict__
    assert "base_ang_pos" not in cfg.observations.actor.__dict__


def test_walk_in_place_is_zero_velocity_specialization():
    """The in-place task keeps the same mode bit but never translates."""
    cfg = RobinionWalkInPlaceEnvCfg()

    assert cfg.commands.base_velocity.gait_command_name == "gait_mode"
    assert "gait_mode" in cfg.observations.actor.__dict__
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (0.0, 0.0)
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (0.0, 0.0)
    assert cfg.commands.base_velocity.ranges.ang_vel_z == (0.0, 0.0)
    assert cfg.rewards.rew_stand_init_pose.params["gait_command_name"] == "gait_mode"
