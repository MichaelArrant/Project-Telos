cd /mnt/c/Users/Michael/Project-Telos
setsid nohup bash experiments/run_stage2_followup.sh > runs/logs/followup.out.txt 2>&1 < /dev/null &
setsid nohup bash experiments/wsl_keepalive_all.sh > /dev/null 2>&1 < /dev/null &
sleep 3; pgrep -af run_stage2_; nvidia-smi --query-gpu=memory.used --format=csv
