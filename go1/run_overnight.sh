#!/usr/bin/env bash
# One command for the whole unattended queue. Needs no internet.
#   ./run_overnight.sh          start (or resume) in the background
#   ./run_overnight.sh status   what is happening now
#   ./run_overnight.sh stop     stop it
cd "$(dirname "$(readlink -f "$0")")" || exit 1
running() { ps -eo pid,args | awk '$2 ~ /python/ && $0 ~ /src\/run_all\.py/ {print $1}'; }
case "${1:-start}" in
  start)
    if [ -n "$(running)" ]; then echo "Already running. Use: ./run_overnight.sh status"; exit 0; fi
    mkdir -p logs
    setsid -f nohup ../.venv/bin/python -u src/run_all.py >> logs/run_all.log 2>&1
    sleep 20
    if [ -n "$(running)" ]; then echo "STARTED. Progress: ./run_overnight.sh status"; tail -3 logs/run_all.log
    else echo "DID NOT START:"; tail -20 logs/run_all.log; fi ;;
  status)
    [ -n "$(running)" ] && echo "RUNNING" || echo "NOT RUNNING"
    tail -8 logs/run_all.log 2>/dev/null
    echo; cat runs/auto/status.md 2>/dev/null ;;
  stop)
    ps -eo pid,args | awk '$2 ~ /python/ && $0 ~ /src\/(run_all|run_train|evaluate|demo_course)\.py/ {print $1}' | xargs -r kill
    echo "stopped. Finished runs are kept; './run_overnight.sh' resumes." ;;
  *) echo "usage: ./run_overnight.sh [start|status|stop]" ;;
esac
