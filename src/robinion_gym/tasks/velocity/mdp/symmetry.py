# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right symmetry transforms for the Robinion velocity policy.

The robot and the task are left-right symmetric: mirroring a state, its velocity commands, and
the gait clock produces another valid state with the same reward. PPO does not know that
invariance, so with a fixed seed and an exactly symmetric reset it can converge to a stable but
asymmetric gait (for example, the left leg taking longer steps than the right). The functions
here provide the mirrored observations and actions consumed by
:class:`~isaaclab_rl.rsl_rl.RslRlSymmetryCfg`; training on both the original and the mirrored
samples removes that spurious degree of freedom without adding a hand-tuned symmetry reward.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["compute_symmetric_states"]


# Sign of each non-joint observation term under a left-right mirror. Joint vectors, the action
# history, and the gait phase are handled separately by ``_term_transform``.
_TERM_SIGNS: dict[str, tuple[float, ...]] = {
    "base_height": (1.0,),
    "base_lin_vel": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "base_lin_pos": (1.0, -1.0),
    "base_ang_pos": (-1.0,),
    "projected_gravity": (1.0, -1.0, 1.0),
    "velocity_commands": (1.0, -1.0, -1.0),
    "gait_mode": (1.0,),
}


@cache
def _mirror_joint_name(name: str) -> str:
    """Return the joint on the opposite side with the same kinematic role."""
    if name.startswith("left_"):
        return "right_" + name[len("left_") :]
    if name.startswith("right_"):
        return "left_" + name[len("right_") :]
    return name


@cache
def _joint_sign(name: str) -> float:
    """Sign mapping a joint angle to its left-right mirrored counterpart.

    The legs use the same axis direction on both sides (hip/ankle roll and hip yaw along +x/+z,
    pitch along +y), so roll and yaw angles change sign while pitch angles keep it. The arms are
    authored with mirrored axes (the right shoulder pitch is -y and the right shoulder roll is
    -x), so their pitch changes sign and their roll keeps it. ``torso_pitch`` and ``head_pitch``
    are centered pitch joints and ``head_yaw`` is a centered yaw joint.
    """
    if "shoulder_pitch" in name:
        return -1.0
    if "shoulder_roll" in name:
        return 1.0
    if name.endswith("_yaw_joint") or name.endswith("_roll_joint"):
        return -1.0
    return 1.0


def _joint_transform(names: tuple[str, ...], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Column permutation and signs that mirror a vector of joint values."""
    index = {name: i for i, name in enumerate(names)}
    perm: list[int] = []
    sign: list[float] = []
    for name in names:
        mirror = _mirror_joint_name(name)
        if mirror not in index:
            raise ValueError(f"Joint '{name}' has no left-right mirror in the joint vector.")
        perm.append(index[mirror])
        sign.append(_joint_sign(name))
    return (
        torch.tensor(perm, dtype=torch.long, device=device),
        torch.tensor(sign, dtype=torch.float, device=device),
    )


def _term_transform(
    name: str,
    dim: int,
    joint_names: tuple[str, ...],
    action_names: tuple[str, ...],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Column permutation and signs that mirror one observation term."""
    if name in _TERM_SIGNS:
        sign = _TERM_SIGNS[name]
        if len(sign) != dim:
            raise ValueError(
                f"Observation term '{name}' has shape ({dim},) but its symmetry signs describe {len(sign)} values."
            )
        return torch.arange(dim, device=device), torch.tensor(sign, device=device)
    if name in ("joint_pos_rel", "joint_vel_rel"):
        return _joint_transform(joint_names, device)
    if name == "last_action":
        return _joint_transform(action_names, device)
    if name == "gait_phase":
        # [sin(left), cos(left), sin(right), cos(right)] -> swap the two leg pairs
        if dim != 4:
            raise ValueError(
                f"Observation term 'gait_phase' has shape ({dim},); the two-leg symmetry "
                "transform expects four values (sin/cos for each leg)."
            )
        return (
            torch.tensor([2, 3, 0, 1], dtype=torch.long, device=device),
            torch.ones(dim, device=device),
        )
    raise ValueError(
        f"Observation term '{name}' has no left-right symmetry transform. Add it to the mdp "
        "symmetry module before using symmetry augmentation."
    )


def _group_transform(
    group: str,
    term_names: tuple[str, ...],
    term_dims: tuple[tuple[int, ...], ...],
    joint_names: tuple[str, ...],
    action_names: tuple[str, ...],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Column permutation and signs that mirror a concatenated observation group."""
    perm: list[int] = []
    sign: list[float] = []
    offset = 0
    for name, dims in zip(term_names, term_dims, strict=True):
        dim = 1
        for size in dims:
            dim *= int(size)
        term_perm, term_sign = _term_transform(name, dim, joint_names, action_names, device)
        perm.extend((term_perm + offset).tolist())
        sign.extend(term_sign.tolist())
        offset += dim
    return (
        torch.tensor(perm, dtype=torch.long, device=device),
        torch.tensor(sign, dtype=torch.float, device=device),
    )


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Augment observations and actions with their left-right mirrors.

    The augmentation doubles the batch: the first half contains the original samples and the
    second half the mirrored samples. The observation layout is resolved from the observation
    manager, so adding or reordering observation terms does not silently misalign the transform.

    Args:
        env: The environment instance (the RSL-RL vector-env wrapper or the unwrapped env).
        obs: Observation dictionary, or None when only actions are transformed.
        actions: Action tensor, or None when only observations are transformed.

    Returns:
        The augmented observation dictionary and action tensor, or None for the input that was
        not provided.
    """
    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    joint_names = tuple(robot.joint_names)
    action_term = base_env.action_manager.get_term("joint_pos")
    action_names = tuple(action_term._joint_names)

    if obs is not None:
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        # TensorDict iteration yields sub-TensorDicts, not keys, so ask for the keys explicitly.
        for group in obs.keys():  # noqa: SIM118
            observation_manager = base_env.observation_manager
            if not observation_manager.group_obs_concatenate[group]:
                raise ValueError(
                    f"Observation group '{group}' is not concatenated; symmetry augmentation "
                    "expects one vector per group."
                )
            term_dims = tuple(tuple(dims) for dims in observation_manager.group_obs_term_dim[group])
            perm, sign = _group_transform(
                group,
                tuple(observation_manager.active_terms[group]),
                term_dims,
                joint_names,
                action_names,
                str(obs[group].device),
            )
            obs_aug[group][:batch_size] = obs[group][:]
            obs_aug[group][batch_size:] = obs[group][:, perm] * sign
    else:
        obs_aug = None

    if actions is not None:
        batch_size = actions.shape[0]
        perm, sign = _joint_transform(action_names, str(actions.device))
        actions_aug = torch.empty(
            batch_size * 2,
            actions.shape[1],
            dtype=actions.dtype,
            device=actions.device,
        )
        actions_aug[:batch_size] = actions[:]
        actions_aug[batch_size:] = actions[:, perm] * sign
    else:
        actions_aug = None

    return obs_aug, actions_aug
