# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the left-right symmetry transform of the Robinion velocity task."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from tensordict import TensorDict

from robinion_gym.tasks.velocity.mdp import symmetry

JOINT_NAMES = (
    "left_hip_yaw_joint",
    "left_hip_roll_joint",
    "left_back_thigh_pitch_joint",
    "left_front_thigh_pitch_joint",
    "left_knee_pitch_joint",
    "left_back_shin_pitch_joint",
    "left_front_shin_pitch_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_yaw_joint",
    "right_hip_roll_joint",
    "right_back_thigh_pitch_joint",
    "right_front_thigh_pitch_joint",
    "right_knee_pitch_joint",
    "right_back_shin_pitch_joint",
    "right_front_shin_pitch_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "torso_pitch_joint",
    "head_yaw_joint",
    "head_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_elbow_yaw_joint",
    "left_elbow_pitch_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_elbow_yaw_joint",
    "right_elbow_pitch_joint",
)

ACTION_NAMES = (
    "left_hip_yaw_joint",
    "left_hip_roll_joint",
    "left_front_thigh_pitch_joint",
    "left_knee_pitch_joint",
    "left_front_shin_pitch_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_yaw_joint",
    "right_hip_roll_joint",
    "right_front_thigh_pitch_joint",
    "right_knee_pitch_joint",
    "right_front_shin_pitch_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "torso_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
)

ACTOR_TERMS = (
    "base_ang_vel",
    "projected_gravity",
    "velocity_commands",
    "joint_pos_rel",
    "joint_vel_rel",
    "gait_phase",
    "last_action",
    "gait_mode",
)
ACTOR_TERM_DIMS = ((3,), (3,), (3,), (29,), (29,), (4,), (19,), (1,))
ACTOR_DIM = sum(dim[0] for dim in ACTOR_TERM_DIMS)

CRITIC_TERMS = (
    "base_height",
    "base_lin_vel",
    "base_ang_vel",
    "projected_gravity",
    "velocity_commands",
    "joint_pos_rel",
    "joint_vel_rel",
    "gait_phase",
    "last_action",
    "gait_mode",
    "base_lin_pos",
    "base_ang_pos",
)
CRITIC_TERM_DIMS = ((1,), (3,), (3,), (3,), (3,), (29,), (29,), (4,), (19,), (1,), (2,), (1,))
CRITIC_DIM = sum(dim[0] for dim in CRITIC_TERM_DIMS)


def _default_joint_positions() -> torch.Tensor:
    """Return the default standing pose, which is left-right symmetric."""
    positions = torch.zeros(len(JOINT_NAMES))
    index = {name: i for i, name in enumerate(JOINT_NAMES)}
    for name in (
        "right_front_thigh_pitch_joint",
        "left_front_thigh_pitch_joint",
        "right_back_thigh_pitch_joint",
        "left_back_thigh_pitch_joint",
    ):
        positions[index[name]] = -0.3
    for name in (
        "right_knee_pitch_joint",
        "left_knee_pitch_joint",
        "right_front_shin_pitch_joint",
        "left_front_shin_pitch_joint",
        "right_back_shin_pitch_joint",
        "left_back_shin_pitch_joint",
        "right_ankle_pitch_joint",
        "left_ankle_pitch_joint",
    ):
        positions[index[name]] = 0.3
    for name in ("right_shoulder_roll_joint", "left_shoulder_roll_joint"):
        positions[index[name]] = -1.4
    return positions


def test_runner_enables_symmetry_augmentation():
    from robinion_gym.tasks.velocity.config.robinion.agents.rsl_rl_ppo_cfg import PPORunnerCfg

    symmetry_cfg = PPORunnerCfg().algorithm.symmetry_cfg
    assert symmetry_cfg is not None
    assert symmetry_cfg.use_data_augmentation
    assert symmetry_cfg.data_augmentation_func is symmetry.compute_symmetric_states


def test_default_pose_is_invariant_under_left_right_mirror():
    default = _default_joint_positions()
    perm, sign = symmetry._joint_transform(JOINT_NAMES, "cpu")
    assert torch.allclose(default * sign, default[perm])


def test_joint_and_action_mirrors_are_involutions():
    for names in (JOINT_NAMES, ACTION_NAMES):
        values = torch.arange(len(names), dtype=torch.float)
        perm, sign = symmetry._joint_transform(names, "cpu")
        mirrored = values[perm] * sign
        assert torch.allclose(mirrored[perm] * sign, values)


def test_gait_phase_pairs_swap_between_legs():
    perm, sign = symmetry._term_transform("gait_phase", 4, JOINT_NAMES, ACTION_NAMES, "cpu")
    values = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert torch.equal(values[perm] * sign, torch.tensor([3.0, 4.0, 1.0, 2.0]))


def test_anchored_position_terms_mirror_as_expected():
    """The critic's anchored pose error flips lateral offset and yaw under a left-right mirror."""
    for name, dim, expected in (
        ("base_lin_pos", 2, (1.0, -1.0)),
        ("base_ang_pos", 1, (-1.0,)),
    ):
        _, sign = symmetry._term_transform(name, dim, JOINT_NAMES, ACTION_NAMES, "cpu")
        assert torch.equal(sign, torch.tensor(expected))


def test_actor_group_mirror_is_an_involution():
    values = torch.arange(ACTOR_DIM, dtype=torch.float)
    perm, sign = symmetry._group_transform("actor", ACTOR_TERMS, ACTOR_TERM_DIMS, JOINT_NAMES, ACTION_NAMES, "cpu")
    mirrored = values[perm] * sign
    assert torch.allclose(mirrored[perm] * sign, values)


def test_critic_group_mirror_is_an_involution():
    """Every privileged critic term must have a left-right transform and be an involution."""
    values = torch.arange(CRITIC_DIM, dtype=torch.float)
    perm, sign = symmetry._group_transform("critic", CRITIC_TERMS, CRITIC_TERM_DIMS, JOINT_NAMES, ACTION_NAMES, "cpu")
    mirrored = values[perm] * sign
    assert torch.allclose(mirrored[perm] * sign, values)


def _fake_env() -> SimpleNamespace:
    """Minimal environment interface used by ``compute_symmetric_states``."""

    class ActionTerm:
        _joint_names = ACTION_NAMES

    class ActionManager:
        @staticmethod
        def get_term(name: str):
            assert name == "joint_pos"
            return ActionTerm()

    class ObservationManager:
        group_obs_concatenate = {"actor": True}
        group_obs_term_dim = {"actor": ACTOR_TERM_DIMS}
        active_terms = {"actor": ACTOR_TERMS}

    class Robot:
        joint_names = list(JOINT_NAMES)

    class Env:
        scene = {"robot": Robot()}
        action_manager = ActionManager()
        observation_manager = ObservationManager()

    return SimpleNamespace(unwrapped=Env())


def test_augmentation_handles_a_tensordict_batch():
    env = _fake_env()
    obs = TensorDict({"actor": torch.randn(4, ACTOR_DIM)}, batch_size=[4])
    actions = torch.randn(4, len(ACTION_NAMES))
    obs_aug, actions_aug = symmetry.compute_symmetric_states(env, obs, actions)

    assert obs_aug is not None and actions_aug is not None
    assert obs_aug.batch_size == torch.Size([8])
    assert torch.equal(obs_aug["actor"][:4], obs["actor"])

    perm, sign = symmetry._group_transform("actor", ACTOR_TERMS, ACTOR_TERM_DIMS, JOINT_NAMES, ACTION_NAMES, "cpu")
    assert torch.allclose(obs_aug["actor"][4:], obs["actor"][:, perm] * sign)

    actions_perm, actions_sign = symmetry._joint_transform(ACTION_NAMES, "cpu")
    assert torch.allclose(actions_aug[4:], actions[:, actions_perm] * actions_sign)
