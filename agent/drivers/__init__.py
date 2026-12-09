"""Drivers: the hands. A driver does, it never decides.

Each one exposes the same shape to `act.py` — a `snapshot()` that says what is there
and a small set of actions that change it — so the loop that drives a web page is the
same loop that will drive a window. No driver calls a model, and none reads the archive.
"""
