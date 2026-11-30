# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils.math import wrap_to_pi

from ..utils import push_recovery_mask

if TYPE_CHECKING:
    from .commands_cfg import UniformLevelVelocityCommandCfg


class PlanarPositionReference:
    """Anchored planar position reference integrated from a body-frame velocity command.

    The reference starts at the robot's pose when it is anchored at episode reset and integrates
    the commanded planar velocity with the measured heading. At the end of a push-recovery window
    it is shifted by the base displacement gained inside the window, which removes the shove
    without resetting the pre-push error.
    The command is expressed in the base frame, so using the measured heading turns it into a
    world-frame displacement without requiring a separate reference heading. Heading errors are
    left to the angular-velocity tracking terms, which keeps the position error a pure
    translational-drift signal.

    The reference error is expressed in the anchor heading frame, so a left-right mirror of the
    state flips only the lateral component. This keeps the signal consistent with the task's
    symmetry augmentation.

    Args:
        num_envs: Number of environments.
        device: Device on which the buffers are allocated.
    """

    def __init__(self, num_envs: int, device: torch.device | str):
        self.anchor_yaw = torch.zeros(num_envs, device=device)
        self.reference_pos_w = torch.zeros(num_envs, 2, device=device)
        self.filtered_error_b = torch.zeros(num_envs, 2, device=device)
        self.initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def anchor(
        self,
        env_ids: Sequence[int] | slice | torch.Tensor,
        root_pos_w: torch.Tensor,
        root_yaw: torch.Tensor,
    ) -> None:
        """Set the reference to the current base pose for the selected environments.

        Args:
            env_ids: Environment indices or a slice of environments.
            root_pos_w: Base planar position in the world frame. Shape is (num_envs, 2).
            root_yaw: Base heading in the world frame. Shape is (num_envs,).
        """
        self.anchor_yaw[env_ids] = root_yaw[env_ids]
        self.reference_pos_w[env_ids] = root_pos_w[env_ids]
        self.initialized[env_ids] = True

    def integrate(
        self,
        command_xy_b: torch.Tensor,
        root_yaw: torch.Tensor,
        dt: float,
    ) -> None:
        """Advance the reference by one step of the commanded body velocity.

        Args:
            command_xy_b: Commanded body-frame planar velocity. Shape is (num_envs, 2).
            root_yaw: Measured base heading in the world frame. Shape is (num_envs,).
            dt: Environment step time (s).
        """
        cos_yaw = torch.cos(root_yaw)
        sin_yaw = torch.sin(root_yaw)
        command_x = command_xy_b[:, 0]
        command_y = command_xy_b[:, 1]
        step_w = torch.stack(
            (
                cos_yaw * command_x - sin_yaw * command_y,
                sin_yaw * command_x + cos_yaw * command_y,
            ),
            dim=-1,
        )
        self.reference_pos_w = torch.where(
            self.initialized.unsqueeze(-1),
            self.reference_pos_w + step_w * dt,
            self.reference_pos_w,
        )

    def error_b(self, root_pos_w: torch.Tensor) -> torch.Tensor:
        """Return ``reference - actual`` in the anchor heading frame.

        Args:
            root_pos_w: Base planar position in the world frame. Shape is (num_envs, 2).

        Returns:
            The planar error in the anchor heading frame. Shape is (num_envs, 2). Unanchored
            environments report zero.
        """
        error_w = self.reference_pos_w - root_pos_w
        cos_yaw = torch.cos(self.anchor_yaw)
        sin_yaw = torch.sin(self.anchor_yaw)
        error_b = torch.stack(
            (
                cos_yaw * error_w[:, 0] + sin_yaw * error_w[:, 1],
                -sin_yaw * error_w[:, 0] + cos_yaw * error_w[:, 1],
            ),
            dim=-1,
        )
        return torch.where(self.initialized.unsqueeze(-1), error_b, torch.zeros_like(error_b))

    def shift(
        self,
        env_ids: Sequence[int] | slice | torch.Tensor,
        offset_w: torch.Tensor,
    ) -> None:
        """Shift the reference by a world-frame offset for the selected environments.

        This is used at the end of a push-recovery window: shifting by the displacement gained
        during the push makes the post-push error equal to the pre-push error, so the shove does
        not have to be walked back and does not reset accumulated drift either.

        Args:
            env_ids: Environment indices or a slice of environments.
            offset_w: World-frame planar displacement. Shape is (len(env_ids), 2).
        """
        self.reference_pos_w[env_ids] += offset_w

    def update_filter(
        self,
        root_pos_w: torch.Tensor,
        alpha: float,
        hold_mask: torch.Tensor | None = None,
    ) -> None:
        """Low-pass filter the position error so the per-step base oscillation is averaged out.

        A walking gait moves the base back and forth within each step even when the net travel is
        exactly the commanded one. Charging the instantaneous error would fight that oscillation,
        so the reward and the critic observe this filtered error instead. The filter is held for
        environments in ``hold_mask`` (the push-recovery window), where the reference is frozen and
        the shove should not leak into the resumed error.

        Args:
            root_pos_w: Base planar position in the world frame. Shape is (num_envs, 2).
            alpha: Filter gain in ``[0, 1]``; ``step_dt / time_constant`` for a first-order filter.
            hold_mask: Optional boolean mask of environments whose filtered error is kept.
        """
        error_b = self.error_b(root_pos_w)
        filtered = self.filtered_error_b + alpha * (error_b - self.filtered_error_b)
        if hold_mask is not None:
            filtered = torch.where(hold_mask.unsqueeze(-1), self.filtered_error_b, filtered)
        self.filtered_error_b = filtered


class UniformLevelVelocityCommand(UniformVelocityCommand):
    """Command generator with a curriculum that ramps velocity ranges up to ``limit_ranges``.

    The command is sampled uniformly within the ranges interpolated between ``ranges`` (level 0)
    and ``limit_ranges`` (level 1). After each command period, the level of each environment is
    increased when the robot tracked the commanded velocity well enough (within ``good_err_threshold``)
    for more than 80% of the steps, and decreased otherwise.

    The term also maintains an anchored planar reference by integrating the commanded body
    velocity, for the accumulated position-drift reward and the privileged critic observations.
    """

    cfg: UniformLevelVelocityCommandCfg
    """The configuration of the command generator."""

    def __init__(self, cfg: UniformLevelVelocityCommandCfg, env):
        super().__init__(cfg, env)
        # curriculum level per environment, in [0, 1]
        self.level = torch.full(
            (self.num_envs,), float(cfg.initial_level), device=self.device
        )
        # per-command-period tracking counters used to advance/retreat the level
        self._num_good_steps = torch.zeros(self.num_envs, device=self.device)
        self._num_steps = torch.zeros(self.num_envs, device=self.device)
        # environments sampled with a zero velocity command. In walk mode these become walk-in-
        # place environments; in stand mode every environment is zeroed regardless.
        self._zero_vel_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._walk_mode = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        # anchored reference used by the position-drift reward and critic observations
        self._position_reference = PlanarPositionReference(self.num_envs, self.device)
        # push-recovery bookkeeping: the reference and filter are frozen during the window, then
        # the reference is shifted by the displacement gained inside it
        self._push_start_pos_w = torch.zeros(self.num_envs, 2, device=self.device)
        self._last_root_pos_w = self.robot.data.root_pos_w.torch[:, :2].clone()
        self._was_in_recovery = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    @property
    def position_error_b(self) -> torch.Tensor:
        """Planar drift ``reference - actual`` in the anchor heading frame (m)."""
        root_pos_w = self.robot.data.root_pos_w.torch[:, :2]
        return self._position_reference.error_b(root_pos_w)

    @property
    def filtered_position_error_b(self) -> torch.Tensor:
        """Low-pass filtered planar drift used by the position-drift reward (m)."""
        return self._position_reference.filtered_error_b

    @property
    def yaw_error(self) -> torch.Tensor:
        """Anchored yaw displacement (rad), wrapped to ``(-pi, pi)``."""
        error = wrap_to_pi(self.robot.data.heading_w.torch - self._position_reference.anchor_yaw)
        return torch.where(self._position_reference.initialized, error, torch.zeros_like(error))

    def _update_metrics(self):
        super()._update_metrics()
        # track how often the robot follows the commanded linear velocity. Only walk-mode steps
        # advance the curriculum: standing in place must not raise the walking command level.
        err = torch.norm(
            self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b.torch[:, :2],
            dim=-1,
        )
        self._num_good_steps += ((err < self.cfg.good_err_threshold) & self._walk_mode).float()
        self._num_steps += self._walk_mode.float()

    def _resample_command(self, env_ids: Sequence[int] | slice):
        num_envs = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        if num_envs == 0:
            return

        # update the level based on the previous command period
        num_steps = self._num_steps[env_ids]
        good_ratio = self._num_good_steps[env_ids] / num_steps.clamp(min=1.0)
        delta = torch.where(good_ratio > 0.8, self.cfg.level_step, -self.cfg.level_step)
        delta = torch.where(num_steps <= 0, 0.0, delta)
        self.level[env_ids] = torch.clip(self.level[env_ids] + delta, min=0.0, max=1.0)
        # reset the counters for the next command period
        self._num_good_steps[env_ids] = 0.0
        self._num_steps[env_ids] = 0.0

        # sample velocity commands within the interpolated ranges
        lv = self.level[env_ids].unsqueeze(-1)

        def interpolate(start, end):
            s = torch.tensor(start, device=self.device, dtype=torch.float)
            e = torch.tensor(end, device=self.device, dtype=torch.float)
            return s + (e - s) * lv

        lin_x = interpolate(self.cfg.ranges.lin_vel_x, self.cfg.limit_ranges.lin_vel_x)
        lin_y = interpolate(self.cfg.ranges.lin_vel_y, self.cfg.limit_ranges.lin_vel_y)
        ang_z = interpolate(self.cfg.ranges.ang_vel_z, self.cfg.limit_ranges.ang_vel_z)

        lo = torch.stack([lin_x[:, 0], lin_y[:, 0], ang_z[:, 0]], dim=-1)
        hi = torch.stack([lin_x[:, 1], lin_y[:, 1], ang_z[:, 1]], dim=-1)
        self.vel_command_b[env_ids] = lo + torch.rand(num_envs, 3, device=self.device) * (hi - lo)

        # heading target (if enabled)
        if self.cfg.heading_command:
            r = torch.rand(num_envs, device=self.device)
            self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
            self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
        # zero-velocity envs (walk in place in walk mode)
        self._zero_vel_env[env_ids] = torch.rand(num_envs, device=self.device) <= self.cfg.rel_standing_envs
        self.is_standing_env[env_ids] = self._zero_vel_env[env_ids]

    def _update_command(self):
        """Zero the velocity command for stand-mode and walk-in-place environments."""
        if self.cfg.gait_command_name is not None:
            self._walk_mode[:] = self._env.command_manager.get_command(self.cfg.gait_command_name)[:, 0] > 0.5
        else:
            self._walk_mode[:] = True
        # Stand mode zeroes the whole command. In walk mode only the sampled zero-command envs are
        # zeroed, so they walk in place instead of translating.
        self.is_standing_env[:] = self._zero_vel_env | ~self._walk_mode
        super()._update_command()
        self._update_position_reference()

    def _update_position_reference(self):
        """Freeze the planar reference during a push and offset it when the window ends.

        The robot has no way to know where it was before a shove, so the reference must not pull it
        back to the pre-push position. During the recovery window the reference and its filter are
        frozen. When the window ends, the reference is shifted by the base displacement gained
        inside the window: the post-push error then equals the pre-push error, so the shove is not
        charged but it does not reset accumulated drift either.
        """
        root_pos_w = self.robot.data.root_pos_w.torch[:, :2]
        root_yaw = self.robot.data.heading_w.torch
        recovery = push_recovery_mask(self._env, self.cfg.push_event_name)
        rising = recovery & ~self._was_in_recovery
        falling = ~recovery & self._was_in_recovery
        if rising.any():
            rising_ids = rising.nonzero(as_tuple=False).squeeze(-1)
            # Use the pre-step position so the first push step is included in the offset.
            self._push_start_pos_w[rising_ids] = self._last_root_pos_w[rising_ids]

        # Anchor fresh environments before freezing or offsetting them.
        unanchored = ~self._position_reference.initialized
        if unanchored.any():
            self._position_reference.anchor(unanchored.nonzero(as_tuple=False).squeeze(-1), root_pos_w, root_yaw)

        if falling.any():
            falling_ids = falling.nonzero(as_tuple=False).squeeze(-1)
            offset_w = root_pos_w[falling_ids] - self._push_start_pos_w[falling_ids]
            self._position_reference.shift(falling_ids, offset_w)

        self._was_in_recovery.copy_(recovery)
        self._last_root_pos_w.copy_(root_pos_w)

        # Zero command inside the window freezes the reference; the held filter keeps the
        # pre-push error for the first reward after recovery.
        command_xy_b = torch.where(recovery.unsqueeze(-1), 0.0, self.vel_command_b[:, :2])
        self._position_reference.integrate(command_xy_b, root_yaw, self._env.step_dt)
        alpha = min(self._env.step_dt / self.cfg.position_filter_time_constant, 1.0)
        self._position_reference.update_filter(root_pos_w, alpha, hold_mask=recovery)

    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            env_ids = slice(None)
        self._num_good_steps[env_ids] = 0.0
        self._num_steps[env_ids] = 0.0
        extras = super().reset(env_ids)
        # The scene and reset events have already written the new pose, so the reference starts
        # from the post-reset base state.
        root_pos_w = self.robot.data.root_pos_w.torch[:, :2]
        self._position_reference.anchor(env_ids, root_pos_w, self.robot.data.heading_w.torch)
        self._position_reference.filtered_error_b[env_ids] = 0.0
        self._push_start_pos_w[env_ids] = 0.0
        self._last_root_pos_w[env_ids] = root_pos_w[env_ids]
        self._was_in_recovery[env_ids] = False
        return extras
