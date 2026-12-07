"""Typed models for what the agent sees on a page."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict


class PageNode(BaseModel):
    """One line of the page snapshot.

    Interactive elements (buttons, links, inputs...) have an ``agent_id``
    that later actions use to refer to them. Context lines such as
    headings, images and text have ``agent_id = None``.
    """

    model_config = ConfigDict(frozen=True)

    agent_id: int | None
    role: str
    name: str
    value: str | None = None
    checked: str | None = None
    disabled: bool = False
    heading_level: int | None = None
    options: tuple[str, ...] = ()

    @property
    def is_interactive(self) -> bool:
        return self.agent_id is not None


class Snapshot(BaseModel):
    """The page as text, cut to fit the size budget (SPEC.md R1.2)."""

    model_config = ConfigDict(frozen=True)

    text: str
    truncated: bool
    omitted_lines: int = 0


class Observation(BaseModel):
    """Everything the agent records about the page at one step (SPEC.md R1)."""

    model_config = ConfigDict(frozen=True)

    url: str
    title: str
    nodes: tuple[PageNode, ...]
    snapshot: Snapshot
    screenshot_path: Path | None = None
