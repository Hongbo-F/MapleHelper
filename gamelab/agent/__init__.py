"""The agent (the plan's S1): what runs her hunts, parks and retreats, and handles how each ends, in one place. The
Supervisor (supervisor.py) runs an activity and its end (`run_once`: the dev commands of gamelab.__main__ and the
simulator), a hunt session from its start to its end (`run_session`: session.py's HuntSession, hunted in segments and
resumed after an answered Lie Detector), and the agent itself (`loop`: its states, `ctl`'s commands, her parks and her
retreat from the Lie Detector between hunts, the hard stop); its ports (ports.py) are what it knows of the game's
window, the Lie Detector alarm, the key player, the clock and the desktop, and whoever it pages; its states
(states.py); its crash marker, lab/session.json (marker.py); her hunter and a hunt's stack built from the parts it's
given (build.py: gamelab.__main__'s, which this package never imports); her care between hunts (care.py).

The agent's process, `python -m gamelab run` (main.py): one at a time, elevated once (elevate.py: a UAC prompt, or the
logon task, task.py), its children perceive, the key player and the viewer in Job objects of their own (jobs.py) kept
running by policy (children.py: the Keeper), the controller behind an interface (host.py: the Supervisor on a thread
of its own), its control pipe (control.py: JSON, this user's processes alone) and `python -m gamelab ctl` at its other
end (ctl.py), the desktop's session end, lock and display (desktop.py), the stack before it refused or its orphan
player adopted (oldstack.py), and the keys it lets go of after its player ended uncleanly (keys.py).

May import: every layer below (perception, localization, motion, attack, control, behavior), and the shared modules.
Nothing is imported here: `import gamelab.agent` loads none of it.
"""
