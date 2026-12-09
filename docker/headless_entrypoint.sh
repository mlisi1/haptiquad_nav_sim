#!/usr/bin/env bash
# Start a virtual display for gzserver's rendering, then keep the container up.
Xvfb :99 -screen 0 1280x1024x24 -nolisten tcp >/tmp/xvfb.log 2>&1 &
exec "${@:-sleep infinity}"
