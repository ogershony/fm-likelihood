"""Run one of fm-geometry's scripts unmodified, with its directory appended to (not prepended to) sys.path.
Needed because fm-geometry/cli/profile.py shadows the stdlib `profile` module that torch 2.10 imports (via cProfile).
    python rao_launch.py cli/eval.py --model pi05 ...
"""
import os
import runpy
import sys

script = os.path.abspath(sys.argv[1])
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != os.path.dirname(script)] + [os.path.dirname(script)]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
