#!/system/bin/sh
# Gate B: single standalone vocom-llm run against the live llama-server (observe only)
cd /data/local/tmp/warm-daemons/prebuilt || exit 2
t0=$(awk -F"[. ]" '{print $1$2}' /proc/uptime)
LD_LIBRARY_PATH=/data/local/tmp/vocom-edge/lib:/data/local/tmp/lib \
VOCOM_LLM_URL=http://127.0.0.1:18081 \
./vocom-llm.f6 "Say one short sentence." > /data/local/tmp/warm-daemons/prebuilt/gate-b.out 2>/data/local/tmp/warm-daemons/prebuilt/gate-b.err
rc=$?
t1=$(awk -F"[. ]" '{print $1$2}' /proc/uptime)
echo "--- reply ---"
cat /data/local/tmp/warm-daemons/prebuilt/gate-b.out
echo "--- stderr ---"
cat /data/local/tmp/warm-daemons/prebuilt/gate-b.err
echo "--- rc=$rc wall_ms=$(( (t1 - t0) * 10 )) ---"
