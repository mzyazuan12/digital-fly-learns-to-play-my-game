#!/bin/zsh
# Double-click to wake the fly and open its home. Close this window or press Control-C to put it to sleep.
cd "$(dirname "$0")" && exec .venv/bin/python -m sim3d.home --open
