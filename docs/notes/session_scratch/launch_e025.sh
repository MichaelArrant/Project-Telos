cd /mnt/c/Users/Michael/Project-Telos
setsid nohup bash experiments/run_stage2_e025.sh > runs/logs/e025.out.txt 2>&1 < /dev/null &
sleep 2; pgrep -af run_stage2_
