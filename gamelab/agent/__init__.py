"""The agent (the plan's S1): what runs her hunts, parks and retreats, and handles how each ends, in one place. The
Supervisor (supervisor.py) runs an activity and its end (`run_once`: the dev commands of gamelab.__main__ and the
simulator, for now); its ports (ports.py) are what it knows of the game's window, the Lie Detector alarm, the key
player and the clock, and whoever it pages; its states (states.py).

May import: every layer below (perception, localization, motion, attack, control, behavior), and the shared modules.
Nothing is imported here: `import gamelab.agent` loads none of it.
"""
