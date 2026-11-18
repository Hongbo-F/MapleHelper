"""The agent (the plan's S1): what runs her hunts, parks and retreats, and handles how each ends, in one place. The
Supervisor (supervisor.py) runs an activity and its end (`run_once`: the dev commands of gamelab.__main__ and the
simulator), a hunt session from its start to its end (`run_session`: session.py's HuntSession, hunted in segments and
resumed after an answered Lie Detector), and the agent itself (`loop`: its states, `ctl`'s commands, her parks and her
retreat from the Lie Detector between hunts, the hard stop); its ports (ports.py) are what it knows of the game's
window, the Lie Detector alarm, the key player, the clock and the desktop, and whoever it pages; its states
(states.py); its crash marker, lab/session.json (marker.py); her hunter and a hunt's stack built from the parts it's
given (build.py: gamelab.__main__'s, which this package never imports).

May import: every layer below (perception, localization, motion, attack, control, behavior), and the shared modules.
Nothing is imported here: `import gamelab.agent` loads none of it.
"""
