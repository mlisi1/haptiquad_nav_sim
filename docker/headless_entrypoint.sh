#!/usr/bin/env bash
# Virtual X display for gzserver; GL goes to the GPU through VirtualGL (EGL)
# (LD_PRELOAD/VGL_DISPLAY from compose.headless.yaml; not for Xvfb itself).
env -u LD_PRELOAD Xvfb :99 -screen 0 1280x1024x24 -nolisten tcp >/tmp/xvfb.log 2>&1 &
(( $# )) || set -- sleep infinity
exec "$@"
