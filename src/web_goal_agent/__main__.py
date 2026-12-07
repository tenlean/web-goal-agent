"""Allow ``python -m web_goal_agent`` as an alternative to the ``agent`` script."""

from web_goal_agent.cli import app

app(prog_name="agent")
