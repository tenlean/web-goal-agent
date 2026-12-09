"""Read the GPU's state with ``nvidia-smi``, so a slow eval can be explained (SPEC.md R7.4).

A local model's speed depends on the GPU: when it gets too hot, it lowers
its clock and the model writes more slowly. The eval records the GPU's
temperature, clock speed, power and any active slowdown reasons at the
start and end of a run, next to the model's tokens per second.

Machines without an NVIDIA GPU, or without ``nvidia-smi``, simply get no
readings; nothing else changes.
"""

import subprocess
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict

QUERY_FIELDS = (
    "name",
    "temperature.gpu",
    "clocks.sm",
    "clocks.max.sm",
    "power.draw",
    "utilization.gpu",
    "clocks_throttle_reasons.active",
)
COMMAND = (
    "nvidia-smi",
    f"--query-gpu={','.join(QUERY_FIELDS)}",
    "--format=csv,noheader,nounits",
)
TIMEOUT_S = 10

# Bits of nvidia-smi's "clocks_throttle_reasons.active" mask that mean the GPU is
# slowing itself down. Idle and application-clock settings aren't slowdowns.
SLOWDOWN_REASONS = {
    0x4: "power cap",
    0x8: "hardware slowdown",
    0x20: "thermal (software)",
    0x40: "thermal (hardware)",
    0x80: "power brake",
}

Runner = Callable[[tuple[str, ...]], str]


class GpuReading(BaseModel):
    """One GPU's state at one moment."""

    model_config = ConfigDict(frozen=True)

    name: str
    temperature_c: int | None
    sm_clock_mhz: int | None
    max_sm_clock_mhz: int | None
    power_w: float | None
    utilization_pct: int | None
    slowdown_reasons: tuple[str, ...] = ()

    def describe(self) -> str:
        """e.g. ``83°C, 1875/2115 MHz, 135 W, 40% busy``, plus any slowdown reasons."""
        parts = [
            _value(self.temperature_c, "°C"),
            f"{_value(self.sm_clock_mhz, '')}/{_value(self.max_sm_clock_mhz, ' MHz')}",
            _value(None if self.power_w is None else round(self.power_w), " W"),
            _value(self.utilization_pct, "% busy"),
        ]
        text = ", ".join(parts)
        if self.slowdown_reasons:
            text += f", slowing down: {', '.join(self.slowdown_reasons)}"
        return text


def read_gpus(run: Runner | None = None) -> tuple[GpuReading, ...]:
    """The state of every NVIDIA GPU, or nothing if ``nvidia-smi`` can't be run."""
    try:
        output = (run or _run_command)(COMMAND)
    except (OSError, subprocess.SubprocessError):
        return ()
    return tuple(parse_line(line) for line in output.splitlines() if line.strip())


def hottest_gpu(readings: tuple[GpuReading, ...]) -> int | None:
    """The highest temperature among ``readings``, if any GPU reported one."""
    temperatures = [gpu.temperature_c for gpu in readings if gpu.temperature_c is not None]
    return max(temperatures, default=None)


def parse_line(line: str) -> GpuReading:
    """One line of ``nvidia-smi --format=csv,noheader,nounits`` output."""
    name, temperature, clock, max_clock, power, utilization, reasons = (
        field.strip() for field in line.split(",")
    )
    return GpuReading(
        name=name,
        temperature_c=_int(temperature),
        sm_clock_mhz=_int(clock),
        max_sm_clock_mhz=_int(max_clock),
        power_w=_float(power),
        utilization_pct=_int(utilization),
        slowdown_reasons=_slowdown_reasons(reasons),
    )


def _run_command(command: tuple[str, ...]) -> str:
    return subprocess.run(
        command, capture_output=True, text=True, check=True, timeout=TIMEOUT_S
    ).stdout


def _slowdown_reasons(mask: str) -> tuple[str, ...]:
    try:
        bits = int(mask, 16)
    except ValueError:
        return ()
    return tuple(label for bit, label in SLOWDOWN_REASONS.items() if bits & bit)


def _int(text: str) -> int | None:
    value = _float(text)
    return None if value is None else round(value)


def _float(text: str) -> float | None:
    """A number, or None for nvidia-smi's "[N/A]" and similar."""
    try:
        return float(text)
    except ValueError:
        return None


def _value(value: float | None, unit: str) -> str:
    return f"?{unit}" if value is None else f"{value}{unit}"
