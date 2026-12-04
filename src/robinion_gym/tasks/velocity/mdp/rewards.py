# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, wrap_to_pi

from .utils import push_recovery_mask

if TYPE_CHECKING:
    from collections.abc import Sequence

    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg
    from isaaclab.sensors import ContactSensor

    from .commands.velocity_command import UniformLevelVelocityCommand


def _gait_mode_mask(env: ManagerBasedRLEnv, command_name: str | None) -> torch.Tensor:
    """Return a per-environment mask that is one when the binary gait command is set.

    ``command_name`` refers to a command term whose first element is 0 for standing and 1 for
    walking. Passing ``None`` disables the gate and returns ones for every environment.
    """
    if command_name is None:
        return torch.ones(env.num_envs, device=env.device)
    return (env.command_manager.get_command(command_name)[:, 0] > 0.5).float()


def joint_pos_target_l2(
    env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos.torch[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)


def joint_deviation_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg | None = None,
    push_event_name: str | None = None,
) -> torch.Tensor:
    """Penalize joint positions that deviate from the default one (squared L2).

    If ``push_event_name`` is given, the penalty is disabled for environments inside a push
    recovery window so the joints can move to recover from the shove.
    """
    if asset_cfg is None:
        asset_cfg = SceneEntityCfg("robot")
    asset: Articulation = env.scene[asset_cfg.name]
    deviation = (
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    value = torch.sum(torch.square(deviation), dim=-1)
    if push_event_name is not None:
        value = value * (~push_recovery_mask(env, push_event_name)).float()
    return value


def joint_deviation_l1_gated(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg | None = None,
    push_event_name: str | None = None,
) -> torch.Tensor:
    """Penalize joint deviation from the default pose with L1, gated off during push recovery."""
    if asset_cfg is None:
        asset_cfg = SceneEntityCfg("robot")
    asset: Articulation = env.scene[asset_cfg.name]
    deviation = (
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    value = torch.sum(torch.abs(deviation), dim=-1)
    if push_event_name is not None:
        value = value * (~push_recovery_mask(env, push_event_name)).float()
    return value


def joint_vel_l2_gated(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg | None = None,
    push_event_name: str | None = None,
) -> torch.Tensor:
    """Penalize joint velocity with L2, gated off during push recovery."""
    if asset_cfg is None:
        asset_cfg = SceneEntityCfg("robot")
    asset: Articulation = env.scene[asset_cfg.name]
    value = torch.sum(
        torch.square(asset.data.joint_vel.torch[:, asset_cfg.joint_ids]), dim=-1
    )
    if push_event_name is not None:
        value = value * (~push_recovery_mask(env, push_event_name)).float()
    return value


def feet_slide_gated(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg | None = None,
    push_event_name: str | None = None,
) -> torch.Tensor:
    """Penalize foot sliding, gated off during push recovery so a recovery step can slide."""
    if asset_cfg is None:
        asset_cfg = SceneEntityCfg("robot")
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    contacts = (
        contact_sensor.data.net_normal_forces_w_history.torch[
            :, :, sensor_cfg.body_ids, :
        ]
        .norm(dim=-1)
        .max(dim=1)[0]
        > 1.0
    )
    body_vel = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]
    value = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    if push_event_name is not None:
        value = value * (~push_recovery_mask(env, push_event_name)).float()
    return value


def base_height_l1(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize base height deviation from ``target_height`` with an L1 (absolute) kernel.

    Unlike :func:`isaaclab.envs.mdp.base_height_l2`, the gradient magnitude stays constant
    instead of shrinking with the error, so small height deviations are corrected as strongly
    as large ones, which keeps the base height tightly tracked.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.abs(asset.data.root_pos_w.torch[:, 2] - target_height)


def base_rp_l1(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize base roll and pitch deviation from level with an L1 (absolute) kernel.

    The base tilt is read from the x/y components of the projected gravity vector in the base
    frame, whose absolute values are summed. Unlike
    :func:`isaaclab.envs.mdp.flat_orientation_l2`, the gradient magnitude stays constant instead
    of shrinking with the error, so a small but persistent body tilt (for example, the residual
    lean left after recovering from a push) is corrected as strongly as a large one, driving the
    base back to level over time.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(asset.data.projected_gravity_b.torch[:, :2]), dim=1)


class stand_still_drift(ManagerTermBase):
    """Reward the base holding its position while the commanded linear velocity is zero.

    An environment that is commanded to walk in place keeps stepping, so its base velocity
    oscillates with every step even when the stride has no net bias. Rewarding the instantaneous
    base velocity would fight that oscillation, so this term low-pass filters the base xy velocity
    (first-order exponential moving average) and applies an exponential kernel to the filtered
    value: only the slowly varying part of the motion, the drift that makes the robot wander, is
    measured, while the per-step oscillation is averaged out.

    The filter is restarted whenever the commanded linear velocity becomes (near) zero and on
    episode reset, so a previous walking state does not leak into the standing window. The term is
    zero for environments that are commanded to translate (``lin_vel_x``/``lin_vel_y`` above
    ``command_threshold``); turning-in-place commands (zero linear velocity) are anchored as well,
    since they should not translate either.

    Args:
        command_name: Name of the command term providing the velocity command.
        asset_cfg: The articulation whose base velocity is tracked.
        std: Standard deviation (m/s) of the exponential kernel; smaller values penalize drift harder.
        time_constant: Time constant (s) of the low-pass filter. Must be well above the gait period
            so the per-step oscillation is averaged out; around 1 s works for the 0.4 s gait clock.
        command_threshold: Linear command norm (m/s) below which the term is active.
        push_event_name: Optional push event whose recovery mask disables the drift reward while
            the robot is being shoved, so its recovery motion is not penalized as drift.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        # filtered base xy velocity (m/s) and standing mask, both per environment
        self._filtered_vel = torch.zeros(env.num_envs, 2, device=env.device)
        self._standing = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        asset_cfg: SceneEntityCfg,
        std: float = 0.05,
        time_constant: float = 1.0,
        command_threshold: float = 1.0e-3,
        push_event_name: str | None = None,
    ) -> torch.Tensor:
        vel_xy = self._asset.data.root_lin_vel_b.torch[:, :2]
        cmd_xy = env.command_manager.get_command(command_name)[:, :2]
        standing = torch.norm(cmd_xy, dim=-1) <= command_threshold
        # restart the filter when the command becomes standing
        restart = standing & ~self._standing
        self._filtered_vel[restart] = 0.0
        # only update while standing; the mask also replaces the stored value elsewhere
        alpha = min(env.step_dt / time_constant, 1.0)
        self._filtered_vel = torch.where(
            standing.unsqueeze(-1),
            self._filtered_vel + alpha * (vel_xy - self._filtered_vel),
            self._filtered_vel,
        )
        self._standing = standing

        error = torch.sum(torch.square(self._filtered_vel), dim=-1)
        value = standing.float() * torch.exp(-error / std**2)
        if push_event_name is not None:
            value = value * (~push_recovery_mask(env, push_event_name)).float()
        return value

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        env_ids = slice(None) if env_ids is None else env_ids
        self._filtered_vel[env_ids] = 0.0
        self._standing[env_ids] = False


class _FilteredTrackingError(ManagerTermBase):
    """Shared low-pass filter for a persistent base-velocity tracking error while walking.

    The tracking kernels are exponential and deliberately broad, so a small persistent velocity
    error costs almost nothing per step. That is enough for PPO to keep a gait that tracks the
    dominant command but slowly crabs sideways or curves away from its heading. This term
    low-pass filters one velocity error component, so the per-step oscillation of a symmetric gait
    averages out and only the net error is penalized.

    The error is measured relative to the command, so the term is valid for every walking command
    (forward, backward, sideways, diagonal, and turning) rather than only for straight travel.
    Restricting it to a narrow straight-travel window left the penalty inactive for most sampled
    commands, so backward travel in particular accumulated heading error without ever being
    charged. The term is inactive only when the command is (near) zero, where the standing terms
    apply. The filter restarts when the command changes and on episode reset, so the error from a
    previous command direction does not leak into the new one.

    Subclasses implement :meth:`_drift_error` and may override :meth:`_command_norm`.

    Args:
        command_name: Name of the command term providing the velocity command.
        asset_cfg: The articulation whose base velocity is tracked.
        time_constant: Time constant (s) of the low-pass filter. Must be well above the gait
            period so the per-step oscillation is averaged out; around 1 s works for the 0.4 s
            gait clock.
        command_threshold: Minimum command norm for the term to be active, so standing and
            walk-in-place commands are left to the standing terms.
        push_event_name: Optional push event whose recovery mask disables the penalty while the
            robot is being shoved, so its recovery motion is not penalized as drift.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        self._filtered_error = torch.zeros(env.num_envs, device=env.device)
        self._active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._last_command = torch.zeros(env.num_envs, 3, device=env.device)

    def _command_norm(self, command: torch.Tensor) -> torch.Tensor:
        """Return the command norm that gates the term."""
        return torch.norm(command, dim=-1)

    def _drift_error(self, command: torch.Tensor) -> torch.Tensor:
        """Return the per-environment velocity error whose slowly varying part is drift."""
        raise NotImplementedError

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        asset_cfg: SceneEntityCfg,
        time_constant: float = 1.0,
        command_threshold: float = 0.05,
        push_event_name: str | None = None,
    ) -> torch.Tensor:
        command = env.command_manager.get_command(command_name)
        active = self._command_norm(command) > command_threshold
        command_changed = torch.norm(command - self._last_command, dim=-1) > 1.0e-6
        restart = active & (~self._active | command_changed)
        self._filtered_error[restart] = 0.0
        alpha = min(env.step_dt / time_constant, 1.0)
        error = self._drift_error(command)
        self._filtered_error = torch.where(
            active,
            self._filtered_error + alpha * (error - self._filtered_error),
            self._filtered_error,
        )
        self._active = active
        self._last_command.copy_(command)

        value = active.float() * torch.abs(self._filtered_error)
        if push_event_name is not None:
            value = value * (~push_recovery_mask(env, push_event_name)).float()
        return value

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        env_ids = slice(None) if env_ids is None else env_ids
        self._filtered_error[env_ids] = 0.0
        self._active[env_ids] = False
        self._last_command[env_ids] = 0.0


class straight_line_drift(_FilteredTrackingError):
    """Penalize the slowly varying lateral tracking error while walking.

    A small persistent velocity error perpendicular to the commanded direction is almost free
    under the broad linear-velocity tracking kernel, which lets PPO keep a gait that tracks the
    forward/backward command but slowly crabs to one side. The filtered perpendicular error
    isolates that net drift from the per-step oscillation of the gait. It is active for every
    translational command, including backward and sideways travel, and the error is signed along
    a fixed perpendicular axis so the filter cancels the gait oscillation before the absolute
    value is taken.
    """

    def _command_norm(self, command: torch.Tensor) -> torch.Tensor:
        return torch.norm(command[:, :2], dim=-1)

    def _drift_error(self, command: torch.Tensor) -> torch.Tensor:
        command_xy = command[:, :2]
        command_norm = torch.norm(command_xy, dim=-1, keepdim=True)
        direction = command_xy / torch.clamp(command_norm, min=1.0e-6)
        perpendicular = torch.stack((-direction[:, 1], direction[:, 0]), dim=-1)
        error_xy = self._asset.data.root_lin_vel_b.torch[:, :2] - command_xy
        return torch.sum(error_xy * perpendicular, dim=-1)


class straight_line_yaw_drift(_FilteredTrackingError):
    """Penalize the slowly varying yaw-rate tracking error while walking.

    A small persistent yaw rate costs almost nothing under the broad angular-velocity tracking
    kernel, so the robot can walk while slowly curving away from its heading. The filtered
    yaw-rate error isolates that heading drift from the yaw oscillation of the gait. It is active
    for every walking command, including backward travel and commanded turns; subtracting the
    commanded yaw rate keeps a commanded turn from being charged as drift.
    """

    def _drift_error(self, command: torch.Tensor) -> torch.Tensor:
        return self._asset.data.root_ang_vel_b.torch[:, 2] - command[:, 2]


class commanded_speed_tracking(ManagerTermBase):
    """Penalize persistent under- or over-speed relative to the planar command.

    The exponential tracking kernel is deliberately broad so that the per-step velocity ripple of
    a walking gait does not dominate the reward. That also makes a persistent speed deficit cheap:
    the policy can settle at roughly 60% of the commanded speed and still collect most of the
    tracking reward. This term low-pass filters the speed error along the commanded direction, so
    only the slowly varying deficit is penalized while the gait oscillation is averaged out.

    The error is the commanded planar speed minus the projection of the base velocity on the
    commanded direction. It is zero when the robot moves at the commanded speed in the commanded
    direction, positive when it under-speeds, and negative when it over-speeds. A small deadband
    ignores tracking noise below ``deadband``. The term is inactive for standing and walk-in-place
    commands, and the filter restarts when the command becomes active and on episode reset.

    Args:
        command_name: Name of the command term providing the velocity command.
        asset_cfg: The articulation whose base velocity is tracked.
        time_constant: Time constant (s) of the low-pass filter. Must be well above the gait
            period so the per-step oscillation is averaged out; around 1 s works for the 0.4 s
            gait clock.
        command_threshold: Minimum planar command norm (m/s) for the term to be active.
        deadband: Speed error (m/s) ignored before the penalty starts.
        push_event_name: Optional push event whose recovery mask disables the penalty while the
            robot is being shoved, so its recovery motion is not penalized as a tracking failure.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        self._filtered_error = torch.zeros(env.num_envs, device=env.device)
        self._active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        asset_cfg: SceneEntityCfg,
        time_constant: float = 1.0,
        command_threshold: float = 0.1,
        deadband: float = 0.02,
        push_event_name: str | None = None,
    ) -> torch.Tensor:
        command = env.command_manager.get_command(command_name)
        cmd_xy = command[:, :2]
        cmd_norm = torch.norm(cmd_xy, dim=-1)
        active = cmd_norm > command_threshold
        direction = cmd_xy / torch.clamp(cmd_norm.unsqueeze(-1), min=1.0e-6)
        speed_along = torch.sum(self._asset.data.root_lin_vel_b.torch[:, :2] * direction, dim=-1)
        error = cmd_norm - speed_along

        # restart the filter when the command enters the active window
        self._filtered_error[active & ~self._active] = 0.0
        alpha = min(env.step_dt / time_constant, 1.0)
        self._filtered_error = torch.where(
            active,
            self._filtered_error + alpha * (error - self._filtered_error),
            self._filtered_error,
        )
        self._active = active

        value = active.float() * torch.clamp(torch.abs(self._filtered_error) - deadband, min=0.0)
        if push_event_name is not None:
            value = value * (~push_recovery_mask(env, push_event_name)).float()
        return value

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        env_ids = slice(None) if env_ids is None else env_ids
        self._filtered_error[env_ids] = 0.0
        self._active[env_ids] = False


def base_position_drift_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    deadband: float = 0.0,
    push_event_name: str | None = None,
) -> torch.Tensor:
    """Penalize accumulated planar position drift with an L1 (absolute) kernel.

    The velocity command term integrates the commanded body velocity into an anchored planar
    reference and low-pass filters the difference between that reference and the actual base
    position in the anchor heading frame. The reward is the L1 norm of the filtered error, so a
    persistent velocity bias that the broad tracking kernels barely notice becomes an accumulating
    cost while the per-step gait oscillation is averaged out. The reference and its filter are
    frozen while the push-recovery mask is active; when the window ends, the reference is shifted
    by the base displacement gained inside it. The shove is therefore not charged as drift, but it
    does not reset accumulated drift either.

    The reference rotates with the measured heading, so heading-tracking errors stay with the
    angular-velocity terms and do not leak into the position penalty.

    Args:
        env: The environment instance.
        command_name: Name of the velocity command term that owns the position reference.
        deadband: Position error (m) ignored before the penalty starts. Leaves small tracking
            errors to the velocity-tracking terms instead of fighting them.
        push_event_name: Optional push event whose recovery mask disables the penalty while the
            robot is being shoved, so its recovery motion is not penalized as drift.
    """
    command_term = cast("UniformLevelVelocityCommand", env.command_manager.get_term(command_name))
    error = command_term.filtered_position_error_b
    value = torch.clamp(torch.sum(torch.abs(error), dim=-1) - deadband, min=0.0)
    if push_event_name is not None:
        value = value * (~push_recovery_mask(env, push_event_name)).float()
    return value


def stand_init_pose_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    std: float = 0.5,
    gait_command_name: str | None = None,
    command_name: str | None = None,
    command_threshold: float = 1.0e-3,
    push_event_name: str | None = None,
) -> torch.Tensor:
    """Reward standing environments for holding the initial joint pose with an L1 kernel.

    The error is the sum of absolute joint deviations from the articulation's default (init) joint
    position. The exponential kernel keeps a constant pull toward the init pose for small errors,
    unlike an L2 kernel whose gradient fades out near the target, so the stance is held tightly.

    The standing mask comes from either the binary gait command (``gait_command_name``) or a
    velocity command whose full command norm is near zero (``command_name``). The term is zero
    while walking, so it does not fight the gait.

    Args:
        asset_cfg: The articulation and the joints whose pose is held.
        std: Scale (rad) of the summed L1 error in the exponential kernel; smaller values pull
            harder on every radian of deviation.
        gait_command_name: Name of the binary stand/walk command term.
        command_name: Name of the velocity command term used as the standing gate.
        command_threshold: Full command norm (m/s and rad/s) below which the robot counts as
            standing.
        push_event_name: Optional push event whose recovery mask disables the pose reward while
            the robot is being shoved, so it can step instead of fighting back to the init pose.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    deviation = (
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    reward = torch.exp(-torch.sum(torch.abs(deviation), dim=-1) / std)

    if gait_command_name is not None:
        standing = 1.0 - _gait_mode_mask(env, gait_command_name)
    elif command_name is not None:
        command = env.command_manager.get_command(command_name)
        standing = (torch.norm(command, dim=-1) <= command_threshold).float()
    else:
        standing = torch.zeros(env.num_envs, device=env.device)
    value = standing * reward
    if push_event_name is not None:
        value = value * (~push_recovery_mask(env, push_event_name)).float()
    return value


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    swing_center: float = 0.25,
    swing_period: float = 0.4,
    command_name=None,
    gait_command_name=None,
) -> torch.Tensor:
    """Reward feet for swinging (being airborne) during their expected swing phase.

    For each foot, the reward is one if the foot is inside a narrow window around the swing
    center of its gait phase and the foot is not in contact with the ground. This is similar to
    a swing reward that rewards feet that are expected to swing but are currently airborne.

    If ``command_name`` is given and the commanded velocity is small (i.e. the agent is not
    supposed to walk), then the reward is zero. If ``gait_command_name`` is given, the reward is
    additionally gated by a binary gait command, so a robot can walk in place while its
    velocity command is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = (
        contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    )

    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(
        1
    )
    phases = []
    for offset_ in offset:
        phase = (global_phase + offset_) % 1.0
        phases.append(phase)
    leg_phase = torch.cat(phases, dim=-1)

    # swing window around each leg phase center
    in_swing_window = torch.abs(leg_phase - swing_center) < 0.5 * swing_period

    reward = torch.sum((in_swing_window & ~is_contact).float(), dim=-1)

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        reward *= cmd_norm > 1.0e-8
    if gait_command_name is not None:
        reward *= _gait_mode_mask(env, gait_command_name)
    return reward


def feet_stance(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    swing_center: float = 0.25,
    swing_period: float = 0.4,
    force_threshold: float = 5.0,
    command_name: str | None = None,
    gait_command_name: str | None = None,
) -> torch.Tensor:
    """Reward feet for being planted during their expected stance phase.

    For each foot, the reward is one while the foot is inside its support (stance) window and in
    contact with the ground. This complements :func:`feet_gait`, which rewards the opposite
    (swing) window, so a gait with a flight phase (both feet airborne) loses the support reward
    instead of getting the swing reward for free.

    If ``command_name`` is given and the commanded velocity is small (i.e. the agent is not
    supposed to translate), then the reward is zero. If ``gait_command_name`` is given, the reward
    is additionally gated by the binary gait command, so a robot can walk in place while its
    velocity command is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = (
        torch.norm(
            contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids], dim=-1
        )
        > force_threshold
    )

    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(
        1
    )
    phases = []
    for offset_ in offset:
        phase = (global_phase + offset_) % 1.0
        phases.append(phase)
    leg_phase = torch.cat(phases, dim=-1)

    # support is the complement of the swing window used by feet_gait
    in_swing_window = torch.abs(leg_phase - swing_center) < 0.5 * swing_period

    reward = torch.sum((~in_swing_window & is_contact).float(), dim=-1)

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        reward *= cmd_norm > 1.0e-8
    if gait_command_name is not None:
        reward *= _gait_mode_mask(env, gait_command_name)
    return reward


def feet_step_length(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    target_offset: float = 0.04,
    std: float = 0.02,
    gait_command_name: str | None = None,
) -> torch.Tensor:
    """Reward each foot for landing ahead of the base and the other foot in the travel direction.

    The term is evaluated on the first contact after a swing, when the foot placement is fixed.
    The touchdown position, expressed in the base heading frame, is projected on the normalized
    commanded planar velocity. A foot that lands ``target_offset`` ahead of the base in that
    direction earns one; a foot that lands under or behind the body earns progressively less
    through an exponential kernel.

    The landing position is also compared with the *other* foot, which must end up at least
    ``target_offset`` behind the landing foot along the same direction. Without the inter-foot
    term a one-sided base placement is not enough: a leading leg can touch down far ahead while
    the other leg only catches up to under the body, and both still satisfy the base criterion.
    The same shortcut appears when walking backwards, where the base criterion alone does not
    force the catch-up leg to pass the leading leg. Since both placements are compared along the
    commanded direction, the term is symmetric for forward, backward, and sideways travel.

    Without this term the gait rewards only constrain *when* a foot is airborne, not *where* it
    lands, so a policy can keep one foot trailing and let the body travel over the planted foot
    before the swing leg catches up. Requiring every landing to pass the planted foot makes taking
    a real step cheaper than that split stance.

    If ``gait_command_name`` is given, the term is additionally gated by the binary gait command.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt).torch[
        :, sensor_cfg.body_ids
    ]

    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, :2]
    base_pos = asset.data.root_pos_w.torch[:, :2]
    base_yaw = euler_xyz_from_quat(asset.data.root_quat_w.torch)[2]

    # project an offset expressed in the world frame on the commanded travel direction
    command = env.command_manager.get_command(command_name)
    command_xy = command[:, :2]
    command_norm = torch.norm(command_xy, dim=-1, keepdim=True)
    direction = command_xy / torch.clamp(command_norm, min=1.0e-6)
    cos_yaw = torch.cos(base_yaw).unsqueeze(1)
    sin_yaw = torch.sin(base_yaw).unsqueeze(1)

    def placement_along_command(
        position: torch.Tensor, reference: torch.Tensor
    ) -> torch.Tensor:
        """Signed placement of ``position`` beyond ``reference`` in the travel direction."""
        delta = position - reference
        # base heading frame (yaw only, roll and pitch ignored)
        forward = cos_yaw * delta[..., 0] + sin_yaw * delta[..., 1]
        lateral = -sin_yaw * delta[..., 0] + cos_yaw * delta[..., 1]
        return forward * direction[:, :1] + lateral * direction[:, 1:]

    # touchdown placement relative to the base keeps the body centered between the feet
    base_placement = placement_along_command(foot_pos, base_pos.unsqueeze(1))
    # touchdown placement relative to the other foot requires a real step that passes it
    other_foot_pos = foot_pos.flip(1)  # the bipedal asset has exactly two feet
    foot_placement = placement_along_command(foot_pos, other_foot_pos)

    shortfall = torch.clamp(target_offset - base_placement, min=0.0) + torch.clamp(
        target_offset - foot_placement, min=0.0
    )
    reward = torch.sum(torch.exp(-shortfall / std) * first_contact.float(), dim=-1)

    # a walk-in-place command has no travel direction to place the feet along
    reward *= command_norm.squeeze(-1) > 1.0e-3
    if gait_command_name is not None:
        reward *= _gait_mode_mask(env, gait_command_name)
    return reward


def arm_swing_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    asset_cfg: SceneEntityCfg,
    amplitude: float,
    std: float,
    phase_offset: float = 0.0,
    command_name: str | None = None,
    gait_command_name: str | None = None,
) -> torch.Tensor:
    """Reward arm swinging that is phase-locked to the gait cycle.

    Each arm's shoulder joint tracks a sinusoidal reference with the gait ``period``. The
    per-arm ``offset`` is in joint space, so the mapping to world-space arm motion depends on the
    joint axes: the left and right shoulder-pitch axes are mirrored in the asset, and equal
    offsets (e.g. ``[0.0, 0.0]``) therefore produce contralateral swing, with each arm moving
    opposite its same-side leg. Setting ``phase_offset`` to :math:`\\pi` makes each arm swing
    forward while the same-side leg is in its support (stance) phase, counter-balancing the legs
    and improving stability.

    The oscillation is centered on the neutral (zero) joint position, so the arms swing about the
    hanging pose rather than a fixed forward offset. If ``command_name`` is given, the reward is
    zero whenever the commanded velocity is (near) zero. If ``gait_command_name`` is given, the
    reward is additionally gated by the binary gait command, so the arms swing while walking in
    place even though the velocity command is zero.
    """
    asset: Articulation = env.scene[asset_cfg.name]

    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(
        1
    )
    phases = [(global_phase + off) % 1.0 for off in offset]
    arm_phase = torch.cat(phases, dim=-1)  # (num_envs, num_arms)

    target = amplitude * torch.sin(2.0 * torch.pi * arm_phase + phase_offset)
    joint_pos = asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
    error = torch.sum(torch.square(joint_pos - target), dim=-1)
    reward = torch.exp(-error / std**2)

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        reward *= cmd_norm > 1.0e-8
    if gait_command_name is not None:
        reward *= _gait_mode_mask(env, gait_command_name)
    return reward


def feet_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    min_height: float,
    std: float,
    tanh_mult: float,
    command_name: str | None = None,
    gait_command_name: str | None = None,
) -> torch.Tensor:
    """Reward the swinging feet for clearing at least ``min_height`` off the ground.

    Only the shortfall below ``min_height`` is penalized, and only while the foot moves
    horizontally, so a swinging foot is free to lift higher than the minimum and a planted foot is
    left unpenalized. If ``gait_command_name`` is given, the reward is additionally gated by the
    binary gait command, so a robot can walk in place while its velocity command is zero.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    foot_z = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    foot_z_shortfall = torch.square(torch.clamp(min_height - foot_z, min=0.0))
    foot_velocity_tanh = torch.tanh(
        tanh_mult
        * torch.norm(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=2)
    )
    reward = foot_z_shortfall * foot_velocity_tanh
    reward = torch.exp(-torch.sum(reward, dim=1) / std)

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        reward *= cmd_norm > 1.0e-8
    if gait_command_name is not None:
        reward *= _gait_mode_mask(env, gait_command_name)
    return reward


def feet_flat_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    period: float,
    offset: list[float],
    swing_center: float = 0.25,
    swing_period: float = 0.4,
    force_threshold: float = 5.0,
) -> torch.Tensor:
    """Reward feet for being flat and fully planted on the ground during their stance phase.

    For each foot, the reward is the squared cosine of the angle between the foot's local up axis
    and the world up axis (i.e. how flat the foot is), but only while the foot is in its support
    (stance) phase of the gait and in contact with the ground. This rewards the robot for
    planting the whole foot on the ground instead of touching with only part of the sole
    (e.g. the toe or heel), and does not penalize the foot being airborne during its swing phase.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = (
        torch.norm(
            contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids], dim=-1
        )
        > force_threshold
    )

    # gait phase per foot
    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(
        1
    )
    phases = []
    for offset_ in offset:
        phases.append((global_phase + offset_) % 1.0)
    leg_phase = torch.cat(phases, dim=-1)

    # swing window around each leg phase center; support is the complement
    in_swing_window = torch.abs(leg_phase - swing_center) < 0.5 * swing_period
    in_support = ~in_swing_window

    asset: Articulation = env.scene[asset_cfg.name]
    foot_quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    up_local = torch.tensor([0.0, 0.0, 1.0], device=env.device, dtype=foot_quat.dtype)
    up_world = quat_apply(foot_quat, up_local.expand_as(foot_quat[..., :3]))

    flatness = torch.clamp(up_world[..., 2], min=0.0)
    return torch.sum(flatness.pow(2) * is_contact.float() * in_support.float(), dim=-1)


def stand_feet_air(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    gait_command_name: str | None = None,
    command_name: str | None = None,
    force_threshold: float = 1.0,
    command_threshold: float = 1.0e-3,
    push_event_name: str | None = None,
) -> torch.Tensor:
    """Penalize airborne feet while the robot is commanded to stand still.

    The standing mask comes from either the binary gait command (``gait_command_name``) or a
    velocity command whose full command norm is near zero (``command_name``). The value is the
    number of feet that are not in contact with the ground, multiplied by the standing mask. It is
    zero while walking, so the penalty makes standing strictly cheaper than stepping without
    constraining the gait.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = (
        torch.norm(
            contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids], dim=-1
        )
        > force_threshold
    )
    if gait_command_name is not None:
        standing = 1.0 - _gait_mode_mask(env, gait_command_name)
    elif command_name is not None:
        command = env.command_manager.get_command(command_name)
        standing = (torch.norm(command, dim=-1) <= command_threshold).float()
    else:
        standing = torch.zeros(env.num_envs, device=env.device)
    value = standing * (~is_contact).float().sum(dim=-1)
    if push_event_name is not None:
        value = value * (~push_recovery_mask(env, push_event_name)).float()
    return value


def feet_flat(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward feet for staying parallel to the ground over the whole gait cycle.

    For each foot, the reward is the squared cosine of the angle between the foot's local up axis
    and the world up axis (i.e. how flat the foot is, independent of its heading). Unlike
    :func:`feet_flat_contact`, this is applied at all times rather than only during stance, so the
    swing foot is discouraged from tilting (toe-up/down or rolling sideways) while it is airborne,
    which encourages a flat, controlled foot pose at touchdown. Yaw (heading) is intentionally not
    constrained here; see :func:`feet_yaw_diff` and :func:`feet_yaw_mean`.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    foot_quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    up_local = torch.tensor([0.0, 0.0, 1.0], device=env.device, dtype=foot_quat.dtype)
    up_world = quat_apply(foot_quat, up_local.expand_as(foot_quat[..., :3]))

    flatness = torch.clamp(up_world[..., 2], min=0.0)
    return torch.sum(flatness.pow(2), dim=-1)


def _get_feet_yaw(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Yaw angle (world z) of each foot body. Shape is (N, num_feet)."""
    asset: Articulation = env.scene[asset_cfg.name]
    quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]  # (N, num_feet, 4)
    num_feet = quat.shape[1]
    yaw = euler_xyz_from_quat(quat.reshape(-1, 4))[2]
    return yaw.reshape(-1, num_feet)


def feet_yaw_diff(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize the yaw (heading) difference between the two feet.

    The reward is the squared angular difference between the feet wrapped to (-pi, pi).
    """
    feet_yaw = _get_feet_yaw(env, asset_cfg)
    return torch.square(
        (feet_yaw[:, 1] - feet_yaw[:, 0] + torch.pi) % (2 * torch.pi) - torch.pi
    )


def feet_yaw_mean(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize the yaw (heading) difference between the base and the mean foot yaw.

    The reward is the squared angular difference between the base yaw and the mean foot
    yaw, wrapped to (-pi, pi).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    feet_yaw = _get_feet_yaw(env, asset_cfg)
    feet_yaw_mean = feet_yaw.mean(dim=-1) + torch.pi * (
        torch.abs(feet_yaw[:, 1] - feet_yaw[:, 0]) > torch.pi
    )
    base_yaw = euler_xyz_from_quat(asset.data.root_quat_w.torch)[2]
    return torch.square(
        (base_yaw - feet_yaw_mean + torch.pi) % (2 * torch.pi) - torch.pi
    )


def feet_yaw_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str | None = None,
    full_gate_vel: float = 0.3,
) -> torch.Tensor:
    """Penalize each foot's yaw relative to the base with an L1 (absolute) kernel.

    Unlike :func:`feet_yaw_mean`, which compares the base yaw against the mean of the two foot
    yaws, this term penalizes every foot independently, so a yaw error on one foot is not averaged
    away by the other foot. Unlike the squared kernels in :func:`feet_yaw_diff` and
    :func:`feet_yaw_mean`, the gradient magnitude does not shrink with the error, so a small but
    persistent swing-leg yaw offset is corrected as strongly as a large one.

    If ``command_name`` is given, the penalty is gated by the commanded yaw rate: it runs at full
    weight when the command is straight (``cmd_yaw == 0``) and fades to zero as ``|cmd_yaw|``
    reaches ``full_gate_vel``. Turning in place requires the swing leg to yaw relative to the base
    so the foot can be placed along the new heading, so the constraint is released while turning.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    feet_yaw = _get_feet_yaw(env, asset_cfg)
    base_yaw = euler_xyz_from_quat(asset.data.root_quat_w.torch)[2]
    error = (feet_yaw - base_yaw.unsqueeze(-1) + torch.pi) % (2 * torch.pi) - torch.pi
    value = torch.sum(torch.abs(error), dim=-1)
    if command_name is not None:
        cmd_yaw = env.command_manager.get_command(command_name)[:, 2]
        gate = torch.clip(1.0 - torch.abs(cmd_yaw) / full_gate_vel, min=0.0, max=1.0)
        value = value * gate
    return value


def feet_ahead_of_base(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    margin: float = 0.0,
) -> torch.Tensor:
    """Penalize the leg assembly being placed in front of the base.

    The forward (base-frame x) offset of each foot from the base is computed in the base heading
    frame, ignoring roll and pitch. The penalty is the forward offset of the rearmost foot beyond
    ``margin``, so it is zero while the trailing foot is behind or under the base, which is the
    case for every normal alternating gait, and only grows when both feet are in front of the
    base (for example, a robot sitting back with its legs stretched forward). This does not limit
    the step length: a swing foot may reach as far forward as it likes as long as the other foot
    is still behind the body.

    Args:
        asset_cfg: The articulation and the foot bodies whose forward offset is measured.
        margin: Allowed forward offset (m) of the rearmost foot before the penalty starts.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, :2]
    base_pos = asset.data.root_pos_w.torch[:, :2]
    base_yaw = euler_xyz_from_quat(asset.data.root_quat_w.torch)[2]

    # forward offset of each foot along the base heading (yaw only)
    delta = foot_pos - base_pos.unsqueeze(1)
    forward = (
        torch.cos(base_yaw).unsqueeze(1) * delta[..., 0]
        + torch.sin(base_yaw).unsqueeze(1) * delta[..., 1]
    )

    # the trailing foot is the one that must stay behind the body
    trailing = torch.min(forward, dim=-1).values
    return torch.clamp(trailing - margin, min=0.0)


def feet_distance(
    env: ManagerBasedRLEnv,
    left_foot_cfg: SceneEntityCfg,
    right_foot_cfg: SceneEntityCfg,
    target_distance: float = 0.25,
    command_name: str | None = None,
    full_gate_vel: float = 0.3,
    push_event_name: str | None = None,
) -> torch.Tensor:
    """Penalize the left foot deviating from the target separation to the right foot.

    The signed lateral (base-frame y) separation ``left - right`` is compared against
    ``target_distance`` and the absolute deviation is penalized, so both a narrow/crossed stance
    and an overly wide stance are discouraged.

    If ``command_name`` is given, the term's weight is gated by the commanded lateral velocity:
    the penalty runs at full weight when the command is straight (``cmd_y == 0``) and fades to
    zero as ``|cmd_y|`` reaches ``full_gate_vel``, since side-stepping naturally changes the
    stance and the planted-foot separation constraint is less meaningful then.
    """
    asset: Articulation = env.scene[left_foot_cfg.name]

    base_yaw = euler_xyz_from_quat(asset.data.root_quat_w.torch)[2]
    left_pos = asset.data.body_pos_w.torch[:, left_foot_cfg.body_ids[0]]
    right_pos = asset.data.body_pos_w.torch[:, right_foot_cfg.body_ids[0]]

    lateral = torch.cos(base_yaw) * (left_pos[:, 1] - right_pos[:, 1]) - torch.sin(
        base_yaw
    ) * (left_pos[:, 0] - right_pos[:, 0])

    value = torch.clip(torch.abs(target_distance - lateral), max=0.5)
    if command_name is not None:
        cmd_y = env.command_manager.get_command(command_name)[:, 1]
        gate = torch.clip(1.0 - torch.abs(cmd_y) / full_gate_vel, min=0.0, max=1.0)
        value = value * gate
    if push_event_name is not None:
        value = value * (~push_recovery_mask(env, push_event_name)).float()
    return value
