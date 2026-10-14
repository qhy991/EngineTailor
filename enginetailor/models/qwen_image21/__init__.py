"""Trusted, initially exact-only Qwen-Image-2.1 observation and acceptance tools.

These tools do not select an optimized engine. Candidate runtime belongs in a
separately dispatched task worktree, never in this protected preparation lane.
"""
