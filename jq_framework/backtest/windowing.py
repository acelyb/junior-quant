"""Validate walk-forward settings before fetching data or slicing dates."""

from __future__ import annotations

import argparse
from numbers import Integral


def _positive_days(name: str, value: object) -> int:
    """Convert fixed-width integers before date arithmetic can overflow."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} 必须是正整数")
    return int(value)


def validate_days(
    train_days: int, test_days: int, step_days: int
) -> tuple[int, int, int]:
    """Return positive training, testing and step lengths in trading days.

    Raises:
        ValueError: A length is missing, nonintegral, boolean or nonpositive.
    """
    return (
        _positive_days("train_days", train_days),
        _positive_days("test_days", test_days),
        _positive_days("step_days", step_days),
    )


def optional_days(
    train_days: int | None, test_days: int | None, step_days: int | None
) -> tuple[int, int, int] | None:
    """Resolve optional windows, defaulting the step to one test period.

    Returns:
        None for a full-history run, otherwise the three validated lengths.

    Raises:
        ValueError: Only part of a window was supplied or a length is invalid.
    """
    if train_days is None and test_days is None and step_days is None:
        return None
    if train_days is None or test_days is None:
        raise ValueError(
            "分窗须同时提供 train_days 和 test_days，step_days 可省略"
        )
    return validate_days(
        train_days, test_days, test_days if step_days is None else step_days
    )


def check_cli(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Reject invalid options before loading configuration or writing files."""
    try:
        optional_days(args.train_days, args.test_days, args.step_days)
    except ValueError as exc:
        message = str(exc)
        for name in ("train_days", "test_days", "step_days"):
            message = message.replace(name, "--" + name.replace("_", "-"))
        parser.error(message)
