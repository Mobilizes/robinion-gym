# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def push_recovery_mask(env: ManagerBasedRLEnv, event_name: str | None) -> torch.Tensor:
    """Return the per-environment push-recovery mask, or all-false when unavailable.

    The push event exposes ``recovery_mask`` while a push is active and for a short settle window
    afterwards. Terms multiply their value by ``1 - mask`` so the policy may take a recovery step
    or brace with its ankles instead of being pulled back into the standing pose during the
    disturbance.

    Args:
        env: The environment instance.
        event_name: Name of the push event term, or ``None`` to disable the gate.

    Returns:
        A boolean tensor of shape ``(num_envs,)`` that is true inside a push-recovery window.
    """
    no_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if event_name is None:
        return no_mask
    try:
        func = env.event_manager.get_term_cfg(event_name).func
    except (KeyError, ValueError):
        return no_mask
    mask = getattr(func, "recovery_mask", None)
    # The event manager may not have instantiated the class term yet; ``getattr`` on the class
    # returns the property descriptor rather than a tensor in that case.
    if not isinstance(mask, torch.Tensor):
        return no_mask
    return mask
