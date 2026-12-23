cd /mnt/c/Users/Michael/Project-Telos
setsid nohup bash experiments/run_stage2_heldout_mjx.sh > /dev/null 2>&1 < /dev/null &
sleep 2; pgrep -af run_stage2_
