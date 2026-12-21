"""Where the research data lives. Never inside the repo (it is public and the data is ~1 GB).

Default: %USERPROFILE%\\SwingEdgeData. Override with the SWINGEDGE_DATA environment variable.
"""
import os

DATA = os.environ.get("SWINGEDGE_DATA", os.path.join(os.path.expanduser("~"), "SwingEdgeData"))
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESEARCH = os.path.join(PROJECT, "research")
PREREG = os.path.join(RESEARCH, "prereg")
REPORTS = os.path.join(RESEARCH, "reports")


def data(*parts):
    return os.path.join(DATA, *parts)
