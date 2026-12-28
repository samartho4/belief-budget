#!/bin/bash
# wait for chaos_extra to finish, then run the contest check
while pgrep -f chaos_extra.py > /dev/null; do sleep 10; done
cd /home/claude/review2_scratch && PYTHONDONTWRITEBYTECODE=1 nice -n 10 python3 contest_lr.py > contest_lr.log 2>&1
