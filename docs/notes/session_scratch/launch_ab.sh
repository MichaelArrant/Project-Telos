cd /mnt/c/Users/Michael/Project-Telos
setsid nohup bash experiments/run_stage2_envcount_ab.sh > /dev/null 2>&1 < /dev/null &
sleep 3
pgrep -af "run_stage2_"
