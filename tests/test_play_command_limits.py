# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the teleoperation command scaling."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "play_control.py"


def _load_play_control():
    """Load the playback script as a module without starting the simulator."""
    name = "robinion_play_control_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _make_args(**overrides):
    args = SimpleNamespace(max_lin_vel_x=None, max_lin_vel_y=None, max_ang_vel_z=None)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _make_term(ranges):
    return SimpleNamespace(
        cfg=SimpleNamespace(limit_ranges=ranges),
        device=torch.device("cpu"),
    )


def test_default_limits_preserve_the_asymmetric_training_range():
    """Backward teleop must not use the larger forward limit."""
    play_control = _load_play_control()
    ranges = SimpleNamespace(
        lin_vel_x=(-0.5, 0.8),
        lin_vel_y=(-0.3, 0.3),
        ang_vel_z=(-0.5, 0.5),
    )

    limits = play_control._command_limits(_make_term(ranges), _make_args())

    torch.testing.assert_close(
        limits,
        torch.tensor([[-0.5, 0.8], [-0.3, 0.3], [-0.5, 0.5]]),
    )
    target = play_control._scale_command(torch.tensor([-1.0, 0.0, 1.0]), limits)
    torch.testing.assert_close(target, torch.tensor([-0.5, 0.0, 0.5]))


def test_cli_override_applies_symmetrically_to_one_axis():
    play_control = _load_play_control()
    ranges = SimpleNamespace(
        lin_vel_x=(-0.5, 0.8),
        lin_vel_y=(-0.3, 0.3),
        ang_vel_z=(-0.5, 0.5),
    )

    limits = play_control._command_limits(
        _make_term(ranges),
        _make_args(max_lin_vel_x=0.4),
    )

    torch.testing.assert_close(
        limits,
        torch.tensor([[-0.4, 0.4], [-0.3, 0.3], [-0.5, 0.5]]),
    )


def test_normalized_command_uses_the_sign_specific_limit():
    play_control = _load_play_control()
    limits = torch.tensor([[-0.5, 0.8], [-0.3, 0.3], [-0.5, 0.5]])

    target = play_control._scale_command(torch.tensor([-0.25, 0.5, -1.0]), limits)

    torch.testing.assert_close(target, torch.tensor([-0.125, 0.15, -0.5]))
