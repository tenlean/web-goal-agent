"""Typed models for what the agent sees on a page."""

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
