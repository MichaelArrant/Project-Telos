pkill -f "experiments/mjx/bench_sac""_env" ; sleep 2
cd /mnt/c/Users/Michael/Project-Telos
sed -i "s/\r$//" experiments/run_stage2_baseline.sh
setsid nohup bash experiments/run_stage2_baseline.sh > /dev/null 2>&1 < /dev/null &
sleep 5
cat runs/logs/stage2_chain.log
pgrep -af "telos_sac.train" | head -3
