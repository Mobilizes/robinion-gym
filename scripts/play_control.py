# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained Robinion policy with live keyboard or gamepad velocity commands.

The script mirrors the ``isaaclab play`` workflow for the registered
``RobinionGym-Velocity-Robinion`` task, but forces ``num_envs=1`` and replaces the random
velocity command generator with a teleoperation command built from live input:

* Keyboard: ``W``/``S`` forward/back, ``A``/``D`` strafe, ``Q``/``E`` turn,
  ``Space`` stop/stand, ``G`` toggle stand/walk, ``F`` shove the robot, ``R`` reset the robot.
* Gamepad: left stick forward/strafe with analog strength, right stick turn with analog
  strength, ``B`` stop/stand, ``Y`` toggle stand/walk, ``A`` shove the robot, ``X`` reset the
  robot.

The stop/stand toggle (``Space``/``B``) latches a zero velocity command, so the robot stops
walking and holds still until the toggle is pressed again. The stand/walk toggle (``G``/``Y``)
switches the binary gait mode: walk mode with a zero velocity command walks in place, and stand
mode forces the velocity command to zero and holds the init pose.

Keyboard and gamepad can be used at the same time. Command changes are low-pass filtered (0.05 s
by default) so taps and stick motion do not step the policy, and the gamepad sticks use a radial
deadzone. Releasing an axis snaps it to zero so the robot stops immediately instead of coasting on
the filter tail. Pass ``--command-smoothing 0`` to send every input change to the policy
immediately. Keyboard state is tracked from key events and cleared when the Kit window loses focus,
so a key released in another window cannot leave the robot walking. Input is not gated on window
focus, which keeps keyboard control working through remote-desktop and livestream clients. The
script pumps the Kit window event queue every 200 Hz control step instead of waiting for the next
rendered frame, so key and gamepad changes do not inherit the 50 Hz render cadence. Pass
``--no-input-pump`` to restore render-cadence input if the extra pump interferes with Kit UI.

The playback loop prints the left-right foot separation every ``--feet-print-interval`` seconds:
the signed lateral distance in the base heading frame, the full 3D distance, and the vertical
difference between the feet. Set the interval to 0 to disable the printout. Pass ``--debug-input``
to print the polled keyboard state, normalized input, target, filtered command, and the loop's
real-time ratio every 0.1 s; use it to check whether both keys of a combination reach Kit and
whether playback is running at wall-clock speed.

The manual shove applies a horizontal force to the robot for a short duration, with the
direction fixed relative to the robot heading when the key/button is pressed. A red arrow
is drawn above the robot while the force is active.

.. code-block:: bash

    # Latest checkpoint, keyboard/gamepad control, Kit window (input needs the Kit window)
    ./isaaclab.sh -p scripts/play_control.py --checkpoint latest

    # Control only the forward/back axis and shove a little harder
    ./isaaclab.sh -p scripts/play_control.py --checkpoint latest \
        --max_lin_vel_y 0.0 --max_ang_vel_z 0.0 --push_force 80

    # Use a specific checkpoint and a custom task
    ./isaaclab.sh -p scripts/play_control.py \
        --checkpoint logs/rsl_rl/robinion_velocity/walk-v5/model_9999.pt \
        --task RobinionGym-Velocity-Robinion
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import RED_ARROW_X_MARKER_CFG
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz

from isaaclab_rl.entrypoints.common import CHECKPOINT_SELECTORS, resolve_checkpoint_selector
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

from isaaclab_tasks.utils import get_checkpoint_path, resolve_task_config, setup_preset_cli

import robinion_gym.tasks  # noqa: F401

if TYPE_CHECKING:
    from isaaclab.assets import Articulation

PROJECT_DIR = Path(__file__).resolve().parents[1]


@dataclass
class InputState:
    """One frame of normalized teleoperation input."""

    lin_x: float = 0.0
    lin_y: float = 0.0
    ang_z: float = 0.0
    toggle_stand: bool = False
    toggle_gait: bool = False
    push: bool = False
    reset: bool = False


class KeyboardGamepadInput:
    """Read the Isaac Sim keyboard and gamepad for SE(2) commands and edge-triggered actions.

    Keyboard state is tracked from key press/release events so a short tap cannot be missed. The
    tracked state is cleared when the Kit window loses focus, which prevents a key whose key-up was
    delivered to another window from staying latched down. Input is intentionally not gated on
    window focus: remote-desktop and livestream clients deliver key events even when the server-side
    window never reports OS focus. Gamepad state is polled. The window event queue is pumped from
    ``advance`` rather than left to Kit's render loop, which keeps input latency tied to the
    control period instead of the render period. Keyboard and gamepad contributions are summed and
    clamped, which allows using both devices at the same time.
    """

    _KEYBOARD_BINDINGS = {
        "forward": "W",
        "backward": "S",
        # WASD movement: A/D strafe like a standard first-person layout, while Q/E turn.
        # This lets W+A move diagonally instead of replacing forward motion with a turn.
        "strafe_left": "A",
        "strafe_right": "D",
        "turn_left": "Q",
        "turn_right": "E",
        "toggle_stand": "SPACE",
        "toggle_gait": "G",
        "push": "F",
        "reset": "R",
    }

    def __init__(self, mode: str, deadzone: float, keyboard_gain: float, pump_events: bool = True):
        """Create the input source.

        Args:
            mode: ``"keyboard"``, ``"gamepad"``, or ``"both"``.
            deadzone: Radial deadzone applied to the gamepad sticks.
            keyboard_gain: Scale factor applied to keyboard axes.
            pump_events: Drain the window event queue on every control step instead of
                waiting for the next rendered frame.
        """
        import carb.input
        import omni.appwindow

        self._carb = carb.input
        self._input = carb.input.acquire_input_interface()
        self._window = omni.appwindow.get_default_app_window()
        if self._window is None:
            raise RuntimeError(
                "No Isaac Sim application window is available. Keyboard and gamepad input need "
                "the Kit window; run with '--viz kit' and without '--headless'."
            )

        # Kit drains the window event queue from app.update(), which only runs on render
        # frames. Pump the windowing layer from the control loop so input does not wait for
        # the next rendered frame. This is non-blocking and must stay on the main thread.
        self._windowing = None
        if pump_events:
            try:
                import carb.windowing

                self._windowing = carb.windowing.acquire_windowing_interface()
            except Exception as exc:
                print(f"[WARN] Low-latency input pump unavailable: {exc}", flush=True)

        self._mode = mode
        self._deadzone = max(0.0, min(deadzone, 0.95))
        self._keyboard_gain = keyboard_gain
        self._keyboard = self._window.get_keyboard() if mode in ("keyboard", "both") else None
        if mode in ("keyboard", "both") and self._keyboard is None:
            raise RuntimeError("No keyboard device was found in the Isaac Sim application window.")

        self._gamepad = None
        self._gamepad_name = ""
        if mode in ("gamepad", "both"):
            self._refresh_gamepad()
            if self._gamepad is None:
                if mode == "gamepad":
                    raise RuntimeError(
                        "No gamepad was found. Connect a controller before starting the script, "
                        "or use '--input keyboard'."
                    )
                print(
                    "[WARN] No gamepad detected; keyboard control is still active. "
                    "Connect a controller and it will be picked up automatically.",
                    flush=True,
                )

        self._prev_toggle_stand = False
        self._prev_toggle_gait = False
        self._prev_push = False
        self._prev_reset = False

        # Track the pressed keys from the event stream. Polling the button flags is unreliable
        # across focus changes, and remote-desktop/livestream clients can deliver key events while
        # the server-side window still reports itself unfocused. Clearing the tracked set on focus
        # loss prevents a key-up delivered to another window from leaving a key latched down.
        self._keys_down: set = set()
        self._keyboard_focused = bool(self._window.is_focused())
        self._keyboard_sub = None
        if self._keyboard is not None:
            self._keyboard_sub = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_keyboard_event)

    def _on_keyboard_event(self, event) -> bool:
        """Track pressed keys from the keyboard event stream."""
        if event.type in (self._carb.KeyboardEventType.KEY_PRESS, self._carb.KeyboardEventType.KEY_REPEAT):
            self._keys_down.add(event.input)
        elif event.type == self._carb.KeyboardEventType.KEY_RELEASE:
            self._keys_down.discard(event.input)
        # Let Kit continue processing the event.
        return True

    def _pump_window_events(self) -> None:
        """Drain pending window events without waiting for the next rendered frame.

        Kit processes the window event queue in ``app.update()``, which the environment only
        calls when ``sim.render_interval`` elapses. With the default 400 Hz physics and a render
        interval of 8, that leaves key presses and gamepad state waiting up to 20 ms before the
        200 Hz control loop sees them. Polling the windowing layer here makes the change visible
        on the next 5 ms policy step. Both calls are non-blocking and only touch the queue; the
        simulation itself still advances at its normal rate.
        """
        if self._windowing is None:
            return
        try:
            self._windowing.poll_events()
            self._windowing.update_input_devices()
            self._input.distribute_buffered_events()
        except Exception as exc:
            self._windowing = None
            print(f"[WARN] Low-latency input pump disabled: {exc}", flush=True)

    def _refresh_gamepad(self) -> None:
        """Look up the first connected gamepad."""
        try:
            gamepad = self._window.get_gamepad(0)
        except Exception:
            gamepad = None
        if gamepad is None:
            return
        try:
            name = self._input.get_gamepad_name(gamepad)
        except Exception:
            return
        if name:
            self._gamepad = gamepad
            changed = name != self._gamepad_name
            self._gamepad_name = name
            if changed:
                print(f"[INFO] Gamepad connected: {name}", flush=True)

    def _raw_key_down(self, name: str) -> bool:
        """Return whether the polled button flags report a bound key as held; debug only."""
        key = getattr(self._carb.KeyboardInput, self._KEYBOARD_BINDINGS[name])
        return bool(self._input.get_keyboard_button_flags(self._keyboard, key) & self._carb.BUTTON_FLAG_DOWN)

    def _update_keyboard_focus(self) -> None:
        """Clear the tracked keys when the Kit window loses focus.

        A key-up delivered to another window never reaches Kit, so the tracked key would otherwise
        stay down and keep the robot walking after release. Input is not gated on focus: remote
        desktop and livestream clients can deliver key events while the server-side window never
        reports OS focus.
        """
        if self._keyboard is None:
            return
        focused = bool(self._window.is_focused())
        if self._keyboard_focused and not focused:
            self._keys_down.clear()
            # Drop latched edges so a toggle held during the focus change does not fire.
            self._prev_toggle_stand = False
            self._prev_toggle_gait = False
            self._prev_push = False
            self._prev_reset = False
        self._keyboard_focused = focused

    def _key_down(self, name: str) -> bool:
        """Return whether a bound keyboard key is held."""
        if self._keyboard is None:
            return False
        return getattr(self._carb.KeyboardInput, self._KEYBOARD_BINDINGS[name]) in self._keys_down

    def _gamepad_down(self, name: str) -> bool:
        """Return whether a gamepad button is held."""
        if self._gamepad is None:
            return False
        button = getattr(self._carb.GamepadInput, name)
        try:
            flags = self._input.get_gamepad_button_flags(self._gamepad, button)
        except Exception:
            self._gamepad = None
            return False
        return bool(flags & self._carb.BUTTON_FLAG_DOWN)

    def _axis(self, positive: str, negative: str) -> float:
        """Return ``positive - negative`` for one analog gamepad axis."""
        if self._gamepad is None:
            return 0.0
        try:
            value = self._input.get_gamepad_value(
                self._gamepad, getattr(self._carb.GamepadInput, positive)
            ) - self._input.get_gamepad_value(self._gamepad, getattr(self._carb.GamepadInput, negative))
        except Exception:
            self._gamepad = None
            return 0.0
        return float(value)

    def _gamepad_sticks(self) -> tuple[float, float, float]:
        """Return the gamepad stick axes after applying a radial deadzone to the left stick."""
        forward = self._axis("LEFT_STICK_UP", "LEFT_STICK_DOWN")
        right = self._axis("LEFT_STICK_RIGHT", "LEFT_STICK_LEFT")
        # Player view: up is forward (+x) and right is -y in the robot base frame.
        lin_x = forward
        lin_y = -right
        magnitude = math.hypot(lin_x, lin_y)
        if magnitude <= self._deadzone:
            lin_x = 0.0
            lin_y = 0.0
        else:
            scale = (magnitude - self._deadzone) / (1.0 - self._deadzone)
            lin_x *= scale / magnitude
            lin_y *= scale / magnitude

        turn_right = self._axis("RIGHT_STICK_RIGHT", "RIGHT_STICK_LEFT")
        if abs(turn_right) <= self._deadzone:
            turn_right = 0.0
        else:
            turn_right = math.copysign((abs(turn_right) - self._deadzone) / (1.0 - self._deadzone), turn_right)
        # Right stick right turns clockwise, which is negative yaw in the base frame.
        return lin_x, lin_y, -turn_right

    def _keyboard_sticks(self) -> tuple[float, float, float]:
        """Return the keyboard axes as ``-1``/``0``/``1`` values."""
        if self._keyboard is None:
            return 0.0, 0.0, 0.0
        forward = float(self._key_down("forward")) - float(self._key_down("backward"))
        strafe = float(self._key_down("strafe_left")) - float(self._key_down("strafe_right"))
        yaw = float(self._key_down("turn_left")) - float(self._key_down("turn_right"))
        return (
            self._keyboard_gain * forward,
            self._keyboard_gain * strafe,
            self._keyboard_gain * yaw,
        )

    def advance(self) -> InputState:
        """Read the devices and return one normalized command frame."""
        self._pump_window_events()
        self._update_keyboard_focus()
        if self._gamepad is None and self._mode in ("gamepad", "both"):
            self._refresh_gamepad()

        lin_x_kb, lin_y_kb, ang_z_kb = self._keyboard_sticks()
        lin_x_gp, lin_y_gp, ang_z_gp = self._gamepad_sticks()

        stand_down = (self._keyboard is not None and self._key_down("toggle_stand")) or self._gamepad_down("B")
        toggle_down = (self._keyboard is not None and self._key_down("toggle_gait")) or self._gamepad_down("Y")
        push_down = (self._keyboard is not None and self._key_down("push")) or self._gamepad_down("A")
        reset_down = (self._keyboard is not None and self._key_down("reset")) or self._gamepad_down("X")
        toggle_stand = stand_down and not self._prev_toggle_stand
        toggle_gait = toggle_down and not self._prev_toggle_gait
        push = push_down and not self._prev_push
        reset = reset_down and not self._prev_reset
        self._prev_toggle_stand = stand_down
        self._prev_toggle_gait = toggle_down
        self._prev_push = push_down
        self._prev_reset = reset_down

        return InputState(
            lin_x=max(-1.0, min(1.0, lin_x_kb + lin_x_gp)),
            lin_y=max(-1.0, min(1.0, lin_y_kb + lin_y_gp)),
            ang_z=max(-1.0, min(1.0, ang_z_kb + ang_z_gp)),
            toggle_stand=toggle_stand,
            toggle_gait=toggle_gait,
            push=push,
            reset=reset,
        )

    def debug_state(self) -> str:
        """Return a compact snapshot of the raw device state for ``--debug-input``."""
        if self._keyboard is None:
            keyboard = "disabled"
        else:
            held = [name for name in self._KEYBOARD_BINDINGS if self._key_down(name)]
            raw = [name for name in self._KEYBOARD_BINDINGS if self._raw_key_down(name)]
            keyboard = (
                f"window_focused={self._keyboard_focused} "
                f"held={','.join(held) if held else '-'} "
                f"raw={','.join(raw) if raw else '-'}"
            )
        gamepad = self._gamepad_name if self._gamepad is not None else "none"
        pump = "on" if self._windowing is not None else "off"
        return f"keyboard({keyboard}) gamepad({gamepad}) input_pump={pump}"


class ForcePusher:
    """Apply a short horizontal force to the robot and draw a debug arrow for it."""

    def __init__(
        self,
        asset: Articulation,
        force: float | None,
        duration_s: float,
        cooldown_s: float,
        direction: str,
        body_expr: str | None,
        visualize: bool,
        arrow_scale: float,
    ):
        """Create the pusher.

        Args:
            asset: The robot articulation.
            force: Net horizontal force in newtons. ``None`` uses ``2.5 * total_mass``, which
                changes the base velocity by about 0.5 m/s over the default 0.2 s duration.
            duration_s: Time the force stays applied.
            cooldown_s: Time before another push can be triggered.
            direction: Push direction relative to the robot heading.
            body_expr: Optional body-name regex. ``None`` applies the force to every body.
            visualize: Whether to draw the force arrow.
            arrow_scale: Arrow length in meters per newton.
        """
        self._asset = asset
        self._env_ids = torch.tensor([0], dtype=torch.int32, device=asset.device)
        self._duration_s = duration_s
        self._cooldown_s = cooldown_s
        self._direction = direction
        self._arrow_scale = arrow_scale
        self._remaining_s = 0.0
        self._cooldown_left_s = 0.0
        self._force_dir_w = torch.zeros(3, device=asset.device)
        self._net_force = 0.0

        self._body_ids = None
        if body_expr is not None:
            body_ids, body_names = asset.find_bodies(body_expr, preserve_order=True)
            if len(body_ids) == 0:
                print(
                    f"[WARN] Push body regex '{body_expr}' matched no bodies; pushing every body instead.",
                    flush=True,
                )
            else:
                self._body_ids = torch.tensor(body_ids, dtype=torch.int32, device=asset.device)
                print(f"[INFO] Push bodies: {body_names}", flush=True)

        mass = asset.data.body_mass.torch[0]
        if self._body_ids is not None:
            mass = mass[self._body_ids]
        self._total_mass = float(mass.sum())
        self._net_force = float(force) if force is not None else 2.5 * self._total_mass
        if self._total_mass <= 0.0:
            raise RuntimeError("The robot has no body mass, so a force push cannot be scaled.")

        print(
            f"[INFO] Push force: {self._net_force:.1f} N for {duration_s:.2f} s "
            f"(robot mass {self._total_mass:.2f} kg, direction {direction})",
            flush=True,
        )

        self._visualizer: VisualizationMarkers | None = None
        if visualize:
            try:
                self._visualizer = VisualizationMarkers(
                    RED_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/PlayControl/push_force")
                )
                self._visualizer.set_visibility(False)
            except Exception as exc:  # markers need a stage-capable visualizer
                print(f"[WARN] Push visualization disabled: {exc}", flush=True)

    @property
    def net_force(self) -> float:
        """Net horizontal force of a push in newtons."""
        return self._net_force

    @property
    def duration_s(self) -> float:
        """Duration of a push in seconds."""
        return self._duration_s

    def _write_force(self, force: torch.Tensor) -> None:
        """Write a horizontal force to the selected bodies."""
        torques = torch.zeros_like(force)
        self._asset.permanent_wrench_composer.set_forces_and_torques_index(
            forces=force,
            torques=torques,
            body_ids=self._body_ids,
            env_ids=self._env_ids,
            is_global=True,
        )

    def trigger(self) -> bool:
        """Start a push in the configured direction if no push is active."""
        if self._remaining_s > 0.0 or self._cooldown_left_s > 0.0:
            return False

        root_quat = self._asset.data.root_quat_w.torch[0].unsqueeze(0)
        heading = float(euler_xyz_from_quat(root_quat)[2])
        if self._direction == "random":
            angle = random.uniform(-math.pi, math.pi)
        else:
            angle = (
                heading
                + {
                    "forward": 0.0,
                    "left": 0.5 * math.pi,
                    "backward": math.pi,
                    "right": -0.5 * math.pi,
                }[self._direction]
            )
        self._force_dir_w = torch.tensor([math.cos(angle), math.sin(angle), 0.0], device=self._asset.device)

        mass = self._asset.data.body_mass.torch[0]
        if self._body_ids is not None:
            mass = mass[self._body_ids]
        weights = mass / mass.sum()
        forces = self._net_force * weights.unsqueeze(-1) * self._force_dir_w.unsqueeze(0)
        self._write_force(forces.unsqueeze(0))

        self._remaining_s = self._duration_s
        self._cooldown_left_s = self._cooldown_s
        self._update_arrow()
        return True

    def cancel(self) -> None:
        """Stop the current push immediately, for example when the robot resets."""
        self._remaining_s = 0.0
        self._write_force(
            torch.zeros(
                1,
                self._asset.num_bodies if self._body_ids is None else len(self._body_ids),
                3,
                device=self._asset.device,
            )
        )
        if self._visualizer is not None:
            self._visualizer.set_visibility(False)

    def update(self, dt: float) -> None:
        """Advance the push timer and hide the arrow once the push ends."""
        if self._cooldown_left_s > 0.0:
            self._cooldown_left_s = max(0.0, self._cooldown_left_s - dt)

        if self._remaining_s <= 0.0:
            return
        self._remaining_s -= dt
        if self._remaining_s > 0.0:
            self._update_arrow()
            return

        self._remaining_s = 0.0
        self._write_force(
            torch.zeros(
                1,
                self._asset.num_bodies if self._body_ids is None else len(self._body_ids),
                3,
                device=self._asset.device,
            )
        )
        if self._visualizer is not None:
            self._visualizer.set_visibility(False)

    def _update_arrow(self) -> None:
        """Place the red arrow above the robot, pointing along the active push."""
        if self._visualizer is None:
            return
        root_pos = self._asset.data.root_pos_w.torch[0]
        translation = (root_pos + torch.tensor([0.0, 0.0, 0.8], device=root_pos.device)).unsqueeze(0)
        heading = torch.atan2(self._force_dir_w[1], self._force_dir_w[0]).reshape(1)
        zeros = torch.zeros_like(heading)
        orientation = quat_from_euler_xyz(zeros, zeros, heading)
        scales = torch.tensor(self._visualizer.cfg.markers["arrow"].scale, device=root_pos.device).repeat(1, 1)
        scales[:, 0] *= self._net_force * self._arrow_scale
        self._visualizer.set_visibility(True)
        self._visualizer.visualize(translations=translation, orientations=orientation, scales=scales)


def _resolve_checkpoint(
    checkpoint: str,
    task_name: str,
    agent_cfg: RslRlBaseRunnerCfg,
    agent_entry_point: str,
) -> str:
    """Resolve a checkpoint path or selector to a local checkpoint file."""
    if checkpoint in CHECKPOINT_SELECTORS:
        log_root_path = PROJECT_DIR / "logs" / "rsl_rl" / agent_cfg.experiment_name
        try:
            return resolve_checkpoint_selector(
                str(log_root_path),
                checkpoint,
                library="rsl_rl",
                task=task_name,
                checkpoint_pattern=r"model_.*\.pt",
                metadata={"agent": agent_entry_point},
            )
        except ValueError:
            # Older runs may not carry the run manifest used by the selector.
            return get_checkpoint_path(
                str(log_root_path),
                agent_cfg.load_run,
                agent_cfg.load_checkpoint,
                sort_alpha=False,
            )

    path = Path(checkpoint).expanduser()
    if path.is_dir():
        return get_checkpoint_path(str(path.parent), path.name, agent_cfg.load_checkpoint)
    return retrieve_file_path(str(path))


def _create_runner(env: RslRlVecEnvWrapper, agent_cfg: RslRlBaseRunnerCfg, resume_path: str):
    """Load the RSL-RL runner and return its inference policy."""
    runner_class = DistillationRunner if agent_cfg.class_name == "DistillationRunner" else OnPolicyRunner
    runner = runner_class(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    try:
        runner.load(resume_path)
    except RuntimeError as exc:
        if "size mismatch" in str(exc):
            raise RuntimeError(
                f"Checkpoint '{resume_path}' is incompatible with the current action/observation "
                "configuration. Retrain, or play a checkpoint from a matching run."
            ) from exc
        raise
    return runner.get_inference_policy(device=str(env.unwrapped.device))


def _axis_limits(bounds: tuple[float, float], override: float | None) -> tuple[float, float]:
    """Return the ``(negative, positive)`` command limits for one axis.

    The trained range can be asymmetric (forward commands are faster than backward ones), so the
    default must preserve both bounds instead of using the larger magnitude in both directions.
    """
    if override is not None:
        return -abs(override), abs(override)
    return float(bounds[0]), float(bounds[1])


def _command_limits(term, args_cli: argparse.Namespace) -> torch.Tensor:
    """Build the per-axis, per-direction command limits from the task config and CLI overrides."""
    ranges = getattr(term.cfg, "limit_ranges", None) or term.cfg.ranges
    limits = [
        _axis_limits(ranges.lin_vel_x, args_cli.max_lin_vel_x),
        _axis_limits(ranges.lin_vel_y, args_cli.max_lin_vel_y),
        _axis_limits(ranges.ang_vel_z, args_cli.max_ang_vel_z),
    ]
    return torch.tensor(limits, device=term.device, dtype=torch.float)


def _scale_command(command: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
    """Map normalized ``[-1, 1]`` input to the per-direction command limits.

    Args:
        command: Normalized command axes, shape ``(3,)``.
        limits: ``(negative, positive)`` limits per axis, shape ``(3, 2)``.

    Returns:
        The command in physical units, shape ``(3,)``.
    """
    return torch.where(command >= 0.0, command * limits[:, 1], command * -limits[:, 0])


def _apply_command(term, command: torch.Tensor) -> None:
    """Write the teleoperation command and keep the command manager from resampling it."""
    term.vel_command_b[0] = command
    term.time_left[0] = 1.0e9
    term.is_standing_env[0] = False


def _use_policy_observation_groups(unwrapped, policy) -> None:
    """Skip observation groups that the inference policy does not consume.

    ``env.step`` computes every observation group, including the critic group that is only needed
    for training. During playback the policy only reads its own groups, so dropping the others
    removes work from the 200 Hz control loop without changing what the policy sees. Call this
    after the runner and policy have been created, since they use the groups during setup.
    """
    group_names = getattr(policy, "obs_groups", None)
    if not group_names:
        return
    if isinstance(group_names, str):
        group_names = (group_names,)

    observation_manager = unwrapped.observation_manager
    active_groups = set(observation_manager.active_terms)
    selected_groups = tuple(name for name in group_names if isinstance(name, str) and name in active_groups)
    if not selected_groups or set(selected_groups) == active_groups:
        return

    def compute_policy_groups(update_history: bool = False):
        return {
            name: observation_manager.compute_group(name, update_history=update_history) for name in selected_groups
        }

    observation_manager.compute = compute_policy_groups


def _run_playback(
    env: RslRlVecEnvWrapper,
    policy,
    input_source: KeyboardGamepadInput,
    pusher: ForcePusher,
    args_cli: argparse.Namespace,
) -> None:
    """Run the policy while streaming keyboard/gamepad commands into the environment."""
    unwrapped = env.unwrapped
    command_term = unwrapped.command_manager.get_term(args_cli.command_term)
    step_dt = unwrapped.step_dt
    limits = _command_limits(command_term, args_cli)
    robot = unwrapped.scene["robot"]
    left_foot_ids, _ = robot.find_bodies("left_foot.*")
    right_foot_ids, _ = robot.find_bodies("right_foot.*")
    feet_print_every = 0
    if args_cli.feet_print_interval > 0.0 and left_foot_ids and right_foot_ids:
        feet_print_every = max(1, round(args_cli.feet_print_interval / step_dt))
    command = torch.zeros(3, device=unwrapped.device)
    smoothing = args_cli.command_smoothing
    num_steps = 0
    stand_mode = bool(args_cli.start_standing)
    debug_every = max(1, round(0.1 / step_dt)) if args_cli.debug_input else 0

    # The play loop owns the command buffers. Preventing resampling keeps the velocity command
    # stable across the automatic reset that follows a fall and keeps the gait mode latched.
    command_term._resample_command = lambda env_ids: None
    # The wrapper reset samples the training walk-in-place flag. Playback drives the command from
    # input, so clear it; otherwise a sampled zero-velocity env would zero every command here.
    command_term._zero_vel_env[:] = False
    _apply_command(command_term, command)

    # Playback only needs the groups consumed by the inference policy, not the critic.
    _use_policy_observation_groups(unwrapped, policy)

    gait_term = None
    if args_cli.gait_mode_term in unwrapped.command_manager.active_terms:
        gait_term = unwrapped.command_manager.get_term(args_cli.gait_mode_term)
        gait_term._resample_command = lambda env_ids: None
        gait_mode = 0.0 if stand_mode else 1.0
        gait_term._command[:] = gait_mode
        print(
            f"[INFO] Gait mode: {'walk' if gait_mode > 0.5 else 'stand'}. Press G or gamepad Y to toggle.",
            flush=True,
        )
    obs, _ = env.reset()

    print(
        "[INFO] Playback is running, press Space or gamepad B to stand, Ctrl+C to stop.",
        flush=True,
    )
    loop_start = time.perf_counter()
    real_time_warned = False
    try:
        while unwrapped.sim.is_running() and not unwrapped.sim.is_stopped():
            step_start = time.perf_counter()
            state = input_source.advance()

            if state.toggle_stand:
                stand_mode = not stand_mode
                if stand_mode:
                    command.zero_()
                    _apply_command(command_term, command)
                if gait_term is not None:
                    gait_mode = 0.0 if stand_mode else 1.0
                    gait_term._command[:] = gait_mode
                print(f"[INFO] {'Standing' if stand_mode else 'Walk mode'}.", flush=True)

            if state.toggle_gait and gait_term is not None:
                gait_mode = 1.0 - gait_mode
                gait_term._command[:] = gait_mode
                stand_mode = gait_mode < 0.5
                if stand_mode:
                    command.zero_()
                    _apply_command(command_term, command)
                print(
                    f"[INFO] Gait mode: {'walk' if gait_mode > 0.5 else 'stand'}",
                    flush=True,
                )

            if state.reset:
                pusher.cancel()
                command.zero_()
                _apply_command(command_term, command)
                obs, _ = env.reset()
                policy_reset = getattr(policy, "reset", None)
                if policy_reset is not None:
                    policy_reset(torch.ones(1, dtype=torch.long, device=unwrapped.device))
                print("[INFO] Robot reset.", flush=True)
                continue

            if stand_mode:
                target = torch.zeros_like(command)
            else:
                target = _scale_command(
                    torch.tensor([state.lin_x, state.lin_y, state.ang_z], device=command.device),
                    limits,
                )
            alpha = 1.0 - math.exp(-step_dt / smoothing) if smoothing > 0.0 else 1.0
            command += alpha * (target - command)
            # Stopping must not wait for the low-pass tail. Snap a released axis to zero so a
            # key-up or a stick returning to its deadzone stops the robot immediately.
            command[target == 0.0] = 0.0
            _apply_command(command_term, command)

            if debug_every and num_steps % debug_every == 0:
                wall_elapsed = time.perf_counter() - loop_start
                sim_elapsed = num_steps * step_dt
                print(
                    f"[DBG] {input_source.debug_state()} "
                    f"realtime={sim_elapsed / max(wall_elapsed, 1.0e-9):.2f}x "
                    f"input=({state.lin_x:+.2f},{state.lin_y:+.2f},{state.ang_z:+.2f}) "
                    f"stand={stand_mode} "
                    f"target=({target[0]:+.2f},{target[1]:+.2f},{target[2]:+.2f}) "
                    f"command=({command[0]:+.2f},{command[1]:+.2f},{command[2]:+.2f})",
                    flush=True,
                )

            if state.push and pusher.trigger():
                print(
                    f"[INFO] Push: {pusher.net_force:.1f} N for {pusher.duration_s:.2f} s.",
                    flush=True,
                )

            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                policy_reset = getattr(policy, "reset", None)
                if policy_reset is not None:
                    policy_reset(dones)

            if bool(dones.any()):
                pusher.cancel()
            pusher.update(step_dt)

            num_steps += 1
            if args_cli.real_time and not real_time_warned and num_steps % 400 == 0:
                wall_elapsed = time.perf_counter() - loop_start
                sim_elapsed = num_steps * step_dt
                if wall_elapsed > 1.15 * sim_elapsed:
                    print(
                        f"[WARN] Playback is running at {sim_elapsed / wall_elapsed:.2f}x real time; "
                        "the robot will respond in slow motion. Raise --render-interval (for example "
                        "16) or lower the render resolution to recover real time.",
                        flush=True,
                    )
                    real_time_warned = True
            if feet_print_every and num_steps % feet_print_every == 0:
                body_pos = robot.data.body_pos_w.torch[0]
                left_pos = body_pos[left_foot_ids[0]]
                right_pos = body_pos[right_foot_ids[0]]
                delta = left_pos - right_pos
                base_yaw = euler_xyz_from_quat(robot.data.root_quat_w.torch)[2][0]
                lateral = torch.cos(base_yaw) * delta[1] - torch.sin(base_yaw) * delta[0]
                print(
                    f"[INFO] feet distance: lateral={lateral.item():+.3f} m "
                    f"3d={torch.linalg.norm(delta).item():.3f} m "
                    f"dz={delta[2].item():+.3f} m",
                    flush=True,
                )
            if args_cli.max_steps is not None and num_steps >= args_cli.max_steps:
                break
            if args_cli.real_time:
                sleep_time = step_dt - (time.perf_counter() - step_start)
                if sleep_time > 0.0:
                    time.sleep(sleep_time)
    except KeyboardInterrupt:
        print("\n[INFO] Playback interrupted.", flush=True)
    finally:
        pusher.cancel()


def main() -> None:
    """Run one robot from a trained policy with interactive velocity commands."""
    parser = argparse.ArgumentParser(
        description="Play a trained Robinion policy with keyboard/gamepad control and manual force pushes.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="RobinionGym-Velocity-Robinion",
        help="Name of the task.",
    )
    parser.add_argument(
        "--agent",
        type=str,
        default="rsl_rl_cfg_entry_point",
        help="RL agent configuration entry point.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="latest",
        help="Checkpoint path, a run directory, or 'latest'/'best'.",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Override the agent's experiment name.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
    parser.add_argument("--max_steps", type=int, default=None, help="Stop after this many policy steps.")
    parser.add_argument(
        "--real-time",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pace playback to the policy step rate.",
    )
    parser.add_argument(
        "--train_env_cfg",
        action="store_true",
        default=False,
        help="Play with the training configuration as-is, skipping play-mode overrides.",
    )
    parser.add_argument(
        "--command-term",
        type=str,
        default="base_velocity",
        help="Name of the velocity command term to drive.",
    )
    parser.add_argument(
        "--gait-mode-term",
        type=str,
        default="gait_mode",
        help="Name of the binary stand/walk command term. Ignored when the task has no such term.",
    )
    parser.add_argument(
        "--start-standing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Start with the stop/stand latch engaged: zero velocity, and stand mode when the task "
            "has a gait-mode command."
        ),
    )
    parser.add_argument(
        "--input",
        type=str,
        choices=("keyboard", "gamepad", "both"),
        default="both",
        help="Input devices to poll. Both devices can drive the robot at once.",
    )
    parser.add_argument(
        "--gamepad-deadzone",
        type=float,
        default=0.08,
        help="Radial deadzone for the gamepad sticks.",
    )
    parser.add_argument(
        "--input-pump",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Drain the Kit window event queue every control step instead of waiting for the next "
            "rendered frame. Lower input latency; disable if it interferes with Kit UI."
        ),
    )
    parser.add_argument(
        "--keyboard-gain",
        type=float,
        default=1.0,
        help="Scale factor applied to keyboard axes.",
    )
    parser.add_argument(
        "--command-smoothing",
        type=float,
        default=0.05,
        help=(
            "Low-pass time constant for command changes in seconds. Smaller is more responsive; "
            "0 sends every change immediately."
        ),
    )
    parser.add_argument(
        "--feet-print-interval",
        type=float,
        default=0.5,
        help=("Print the left-right foot separation every N seconds; 0 disables the printout."),
    )
    parser.add_argument(
        "--debug-input",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=("Print the polled keyboard state, normalized input, target, and command every 0.1 s."),
    )
    parser.add_argument(
        "--max-lin-vel-x",
        type=float,
        default=None,
        help=(
            "Symmetric forward/backward command limit in m/s. Defaults to the task's trained "
            "per-direction limits."
        ),
    )
    parser.add_argument(
        "--max-lin-vel-y",
        type=float,
        default=None,
        help="Symmetric strafe command limit in m/s. Defaults to the task's trained per-direction limits.",
    )
    parser.add_argument(
        "--max-ang-vel-z",
        type=float,
        default=None,
        help="Symmetric turn command limit in rad/s. Defaults to the task's trained per-direction limits.",
    )
    parser.add_argument(
        "--episode-length-s",
        type=float,
        default=1.0e9,
        help="Episode length in seconds. The default effectively disables the time-out reset.",
    )
    parser.add_argument(
        "--render-interval",
        type=int,
        default=8,
        help=(
            "Render every N physics steps (400 Hz physics); 0 keeps the task setting. Raise this "
            "if playback runs below real time."
        ),
    )
    parser.add_argument(
        "--follow-camera",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep the viewport centered on the robot while it walks.",
    )
    parser.add_argument(
        "--push-force",
        type=float,
        default=None,
        help="Net horizontal push force in N. Defaults to 2.5x the robot mass.",
    )
    parser.add_argument(
        "--push-duration",
        type=float,
        default=0.2,
        help="Time the push force stays applied in seconds.",
    )
    parser.add_argument(
        "--push-cooldown",
        type=float,
        default=0.5,
        help="Time after a push before another one can be triggered in seconds.",
    )
    parser.add_argument(
        "--push-direction",
        type=str,
        choices=("forward", "backward", "left", "right", "random"),
        default="forward",
        help="Push direction relative to the robot heading.",
    )
    parser.add_argument(
        "--push-body",
        type=str,
        default=None,
        help="Optional body-name regex for the push. Defaults to every body (acceleration-style push).",
    )
    parser.add_argument(
        "--push-vis",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw a red arrow above the robot while the push is active.",
    )
    parser.add_argument(
        "--push-arrow-scale",
        type=float,
        default=0.01,
        help="Push arrow length in meters per newton.",
    )
    add_launcher_args(parser)
    args_cli, hydra_args = setup_preset_cli(parser)

    if getattr(args_cli, "headless", False) or os.environ.get("HEADLESS") == "1":
        parser.error("Interactive play needs the Kit window; unset HEADLESS and use --viz kit.")
    # Keyboard/gamepad polling goes through the Kit application window.
    if getattr(args_cli, "visualizer", None) is None:
        args_cli.visualizer = ["kit"]
    elif "kit" not in args_cli.visualizer:
        print(
            "[WARN] Keyboard/gamepad input needs the Kit window. Add 'kit' to --viz or input will not reach the robot.",
            flush=True,
        )

    # Resolve the task configuration with play-mode overrides, exactly like `isaaclab play`.
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task,
        args_cli.agent,
        play_mode=not args_cli.train_env_cfg,
        overrides=hydra_args,
    )
    env_cfg: ManagerBasedRLEnvCfg
    agent_cfg: RslRlBaseRunnerCfg

    if args_cli.experiment_name is not None:
        agent_cfg.experiment_name = args_cli.experiment_name
    if args_cli.seed is not None:
        agent_cfg.seed = random.randint(0, 10000) if args_cli.seed == -1 else args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device
    env_cfg.seed = agent_cfg.seed

    # The whole point of this script: never simulate more than one robot.
    env_cfg.scene.num_envs = 1
    env_cfg.episode_length_s = args_cli.episode_length_s
    if args_cli.render_interval > 0:
        env_cfg.sim.render_interval = args_cli.render_interval
    if args_cli.follow_camera:
        # The viewport eye/lookat become offsets from the robot root instead of world points.
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        # Zoom in on the single robot. The task default (8 m back, 5 m up) frames a whole
        # training scene and leaves one robot too small to read its pose while driving it.
        env_cfg.viewer.eye = (3.0, 0.0, 1.4)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.3)

    # Play mode keeps the automatic push event at its trained strength. Replace it with the
    # manual push so the robot is only shoved when the user asks for it.
    events = getattr(env_cfg, "events", None)
    if events is not None and hasattr(events, "push_robot"):
        events.push_robot = None

    # Playback never uses rewards. The task has ~30 reward terms and evaluating them every 5 ms
    # costs more than the physics and observations together, which was enough to make the loop
    # miss real time and turn every input into delayed slow-motion motion.
    env_cfg.rewards = None

    task_name = args_cli.task.split(":")[-1]
    resume_path = _resolve_checkpoint(args_cli.checkpoint, task_name, agent_cfg, args_cli.agent)
    print(f"[INFO] Task: {task_name}", flush=True)
    print(f"[INFO] Environments: {env_cfg.scene.num_envs}", flush=True)
    print(f"[INFO] Checkpoint: {resume_path}", flush=True)

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(task_name, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        policy = _create_runner(env, agent_cfg, resume_path)

        input_source = KeyboardGamepadInput(
            mode=args_cli.input,
            deadzone=args_cli.gamepad_deadzone,
            keyboard_gain=args_cli.keyboard_gain,
            pump_events=args_cli.input_pump,
        )
        robot: Articulation = env.unwrapped.scene["robot"]
        pusher = ForcePusher(
            asset=robot,
            force=args_cli.push_force,
            duration_s=args_cli.push_duration,
            cooldown_s=args_cli.push_cooldown,
            direction=args_cli.push_direction,
            body_expr=args_cli.push_body,
            visualize=args_cli.push_vis,
            arrow_scale=args_cli.push_arrow_scale,
        )

        print(
            "[INFO] Controls: W/S forward/back, A/D strafe, Q/E turn, G stand/walk, F push, R reset. "
            "Gamepad: left stick move, right stick turn, Y stand/walk, A push, X reset.",
            flush=True,
        )
        try:
            _run_playback(env, policy, input_source, pusher, args_cli)
        finally:
            env.close()


if __name__ == "__main__":
    main()
