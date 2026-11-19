"""The agent's logon task (the plan's S1, [AGT] 4.3; owner question 70): `\\gamelab\\agent`, which starts
`python -m gamelab run --foreground` under pythonw 30 s after the user logs on, elevated with no prompt (Highest
available, on the user's own desktop: SendInput and DXGI need it), and which `ctl start` and a plain `run` run at once
(`schtasks /Run`: no prompt, and it outlives whoever ran it). No restart on failure in S1 (decision 6 is S3's): an
agent that died leaves lab/session.json unclean for its next start.

`install` (`run --install-task`, elevated) writes the task's XML (`task_xml`, UTF-16 with its BOM) to
lab/agent-task.xml, registers it with `schtasks /Create /XML ... /F` and deletes the file; `remove` deletes the task,
`start` runs it, `installed` asks whether it's there. `schtasks` is the module's only call outside the process: the
tests refuse it (tests/conftest.py) and fake it where they need one.
"""

import os
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

from .. import paths

TASK = r"\gamelab\agent"
XML_NAME = "agent-task.xml"  # (in the lab while it's registered, deleted after)
DELAY = "PT30S"  # after the user's logon: the desktop and the network up before the first page
ARGUMENTS = "-X utf8 -m gamelab run --foreground"
NS = "http://schemas.microsoft.com/windows/2004/02/mit/task"


def task_xml(user: str, command: str, arguments: str, folder: str) -> str:
    """The task's definition (Task Scheduler's XML, each part with a reason): at `user`'s logon, DELAY later; as
    `user`, on their desktop (InteractiveToken), elevated (HighestAvailable); one at a time (IgnoreNew); on battery
    too; no time limit (the default PT72H would kill the agent and its Jobs after 3 days); at normal priority (the
    default 7, below normal, the children would inherit, and perceive runs at normal); `command` (pythonw) with
    `arguments` in `folder` (the repo)."""
    u, c, a, f = escape(user), escape(command), escape(arguments), escape(folder)
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="{NS}">
  <RegistrationInfo>
    <Description>gamelab's agent (python -m gamelab run): perceive, the key player and the viewer as its children, elevated with no prompt</Description>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <UserId>{u}</UserId>
      <Delay>{DELAY}</Delay>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>{u}</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>HighestAvailable</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>5</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{c}</Command>
      <Arguments>{a}</Arguments>
      <WorkingDirectory>{f}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


def schtasks(*args: str) -> subprocess.CompletedProcess:
    """`schtasks <args>`, waited for, its output kept (the module's only call outside the process)."""
    return subprocess.run(["schtasks", *args], capture_output=True, text=True, timeout=60)


def user() -> str:
    """The user the task runs as, DOMAIN\\user (this process's: USERDOMAIN, USERNAME)."""
    return f"{os.environ.get('USERDOMAIN', '.')}\\{os.environ.get('USERNAME', '')}"


def install(folder: Path | None = None, command: str | None = None) -> int:
    """The task registered (or replaced: /F) from its XML, written to `folder` (the lab by default) as UTF-16 with a
    BOM and deleted after; `command` the interpreter (None: pythonw beside this one, agent.elevate.pythonw). schtasks'
    exit code (0: done)."""
    from . import elevate
    path = (paths.LAB if folder is None else Path(folder)) / XML_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    text = task_xml(user(), command or str(elevate.pythonw()), ARGUMENTS, str(paths.REPO))
    path.write_text(text, encoding="utf-16")  # (its BOM written first)
    try:
        return schtasks("/Create", "/TN", TASK, "/XML", str(path), "/F").returncode
    finally:
        path.unlink(missing_ok=True)


def remove() -> int:
    """The task deleted: schtasks' exit code."""
    return schtasks("/Delete", "/TN", TASK, "/F").returncode


def start() -> int:
    """The task run now (the agent started elevated with no prompt): schtasks' exit code."""
    return schtasks("/Run", "/TN", TASK).returncode


def installed() -> bool:
    """Whether the task is registered (schtasks /Query)."""
    try:
        return schtasks("/Query", "/TN", TASK).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
