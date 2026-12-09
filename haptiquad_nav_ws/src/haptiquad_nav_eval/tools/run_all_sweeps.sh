#!/usr/bin/env bash
# run_all_sweeps.sh -- set up a machine and run the three simulation sweeps
# (event rule + hardware speeds, contact_probe.yaml on main) one after another.
#
# New machine, once:
#   1. Linux with Docker + the compose plugin. compose.yaml needs an X display
#      and the NVIDIA container runtime; without them (headless box, rootless
#      Docker) export COMPOSE_FILE=compose.headless.yaml for every command
#      below: gzserver then renders on the CPU into Xvfb.
#   2. git clone --recurse-submodules https://github.com/mlisi1/haptiquad_nav_sim.git
#      (branch main; submodules use https URLs, no SSH key needed).
#   3. Copy anymal_sim/ (proprietary, not in git: anymal_docker_image.tar,
#      source/, ...) from the original machine into the clone's root.
#   4. haptiquad_nav_ws/src/haptiquad_nav_eval/tools/run_all_sweeps.sh setup
#      (loads the base image, builds haptiquad_nav_sim:latest, starts the
#      container, builds the whole workspace).
#
# Then, from the repo root or anywhere:
#   run_all_sweeps.sh smoke    # ~12 trials per sweep, tags <tag>_smoke (~30 min)
#   run_all_sweeps.sh full     # timing -> mass -> tuning, tags from the yaml files
#   run_all_sweeps.sh status   # progress / ETA of every runner-managed tag
#   run_all_sweeps.sh stop     # stop whatever sweep is running (from any shell)
#
# Stop with `run_all_sweeps.sh stop`, then Ctrl-C the run_all_sweeps.sh shell
# (Ctrl-C alone, e.g. under `| tee`, can leave the stack in the container
# running). Each sweep resumes where it stopped (rerun the same command after a reboot
# or Ctrl-C); a finished tag is skipped. Results: haptiquad_nav_ws/src/
# haptiquad_nav_eval/.results/<tag>/ (csv/, plots/, runner_logs/). Copy those
# directories back to the original machine.
#
# Leave the machine to it: the sim runs with a private ROS master (11411) and
# Gazebo master (11445), no GUI. Don't run another Gazebo/ROS sim meanwhile.
# Run it inside tmux/screen (or nohup) so closing the terminal doesn't stop it.

set -u
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$script_dir/../../../.." && pwd)
run=$script_dir/run_sweep.sh
CONTAINER=haptiquad_nav_sim
WS_CONTAINER=/home/anydev/anymal_ws

log() { echo "[$(date '+%F %T')] $*"; }

setup() {
  cd "$repo" || exit 1
  [[ -f anymal_sim/anymal_docker_image.tar ]] || {
    echo "anymal_sim/anymal_docker_image.tar missing: copy anymal_sim/ from the original machine" >&2; exit 1; }
  if ! docker image inspect anymal_sim_base:latest >/dev/null 2>&1; then
    log "loading the ANYmal base image (~5 GB)"
    bash build.bash || exit 1
  fi
  local cf=${COMPOSE_FILE:-compose.yaml}
  log "building haptiquad_nav_sim:latest"
  docker build -f docker/Dockerfile -t haptiquad_nav_sim:latest . || exit 1
  if [[ $cf != compose.yaml ]]; then
    log "building the $cf image"
    docker compose -f "$cf" build || exit 1
  fi
  docker compose -f "$cf" up -d || exit 1
  log "building the workspace (first time: everything)"
  docker exec $CONTAINER bash -c "source /opt/ros/noetic/setup.bash && cd $WS_CONTAINER && catkin_make" \
    || { echo "catkin_make failed" >&2; exit 1; }
  log "setup done -- next: $0 smoke"
}

sweeps() {  # sweeps <extra env...>: timing first (shortest), tuning last (longest)
  local rc=0
  for s in timing mass tuning; do
    log "=== $s ==="
    env "$@" "$run" "$s" || { rc=$?; log "$s failed (rc=$rc) -- see its runner_logs; continuing"; }
    # Built once per invocation; the later sweeps reuse it.
    set -- "$@" SKIP_BUILD=1
  done
  "$run" status
  return $rc
}

case "${1:-}" in
  setup)  setup ;;
  smoke)  sweeps SMOKE_TRIALS="${SMOKE_TRIALS:-12}" ;;
  full)   sweeps ;;
  status) "$run" status ;;
  stop)
    # The inner runner (in the container, pid: host) writes its pid per tag;
    # SIGINT makes it tear the stack down cleanly. Later sweeps of a running
    # run_all_sweeps.sh would still start: Ctrl-C that shell too.
    found=0
    for f in "$script_dir"/../.results/*/runner_logs/inner.pid; do
      [[ -f $f ]] || continue
      p=$(cat "$f")
      if [[ $(cat /proc/$p/cmdline 2>/dev/null | tr '\0' ' ') == *"run_sweep.sh --inner"* ]]; then
        log "stopping $(basename "$(dirname "$(dirname "$f")")") (pid $p)"; kill -INT "$p"; found=1
      fi
    done
    (( found )) || log "no running sweep" ;;
  *) echo "usage: $0 <setup|smoke|full|status|stop>" >&2; exit 2 ;;
esac
