cd /mnt/c/Users/Michael/Project-Telos
pkill -f run_stage2_queue.sh; sleep 1
setsid nohup bash experiments/run_stage2_queue.sh > runs/logs/overnight_queue.out.txt 2>&1 < /dev/null &
sleep 3
pgrep -af "run_stage2_"; cat runs/logs/overnight_heartbeat.log
