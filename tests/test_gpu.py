"""Tests for reading the GPU's state with nvidia-smi, using canned output (R7.4)."""

import subprocess

from web_goal_agent.eval.gpu import COMMAND, GpuReading, hottest_gpu, parse_line, read_gpus

HOT_LINE = "NVIDIA GeForce RTX 2070 SUPER, 87, 1410, 2115, 128.40, 98, 0x0000000000000060"


def test_reading_parses_every_field_and_names_slowdowns() -> None:
    """R7.4: temperature, clocks, power and busy-ness, and why the GPU is slowing down."""
    assert parse_line(HOT_LINE) == GpuReading(
        name="NVIDIA GeForce RTX 2070 SUPER",
        temperature_c=87,
        sm_clock_mhz=1410,
        max_sm_clock_mhz=2115,
        power_w=128.4,
        utilization_pct=98,
        slowdown_reasons=("thermal (software)", "thermal (hardware)"),
    )
    assert parse_line(HOT_LINE).describe() == (
        "87°C, 1410/2115 MHz, 128 W, 98% busy, slowing down: thermal (software), thermal (hardware)"
    )


def test_idle_bit_is_not_a_slowdown_and_missing_values_are_unknown() -> None:
    reading = parse_line("Some GPU, 40, [N/A], 2115, [N/A], 0, 0x0000000000000001")
    assert reading.slowdown_reasons == ()
    assert reading.describe() == "40°C, ?/2115 MHz, ? W, 0% busy"


def test_every_gpu_is_read_with_one_command() -> None:
    seen: list[tuple[str, ...]] = []

    def run(command: tuple[str, ...]) -> str:
        seen.append(command)
        return f"{HOT_LINE}\n{HOT_LINE}\n"

    assert len(read_gpus(run)) == 2
    assert seen == [COMMAND]


def test_no_nvidia_smi_means_no_readings() -> None:
    """R7.4: machines without an NVIDIA GPU still run the eval, with no GPU line."""

    def missing(command: tuple[str, ...]) -> str:
        raise FileNotFoundError("nvidia-smi")

    def failing(command: tuple[str, ...]) -> str:
        raise subprocess.CalledProcessError(9, command)

    assert read_gpus(missing) == ()
    assert read_gpus(failing) == ()


def test_hottest_gpu_ignores_unknown_temperatures() -> None:
    cool = parse_line("A, 61, 1, 2, 3, 4, 0x0")
    unknown = parse_line("B, [N/A], 1, 2, 3, 4, 0x0")
    assert hottest_gpu((cool, unknown, parse_line(HOT_LINE))) == 87
    assert hottest_gpu((unknown,)) is None
    assert hottest_gpu(()) is None
