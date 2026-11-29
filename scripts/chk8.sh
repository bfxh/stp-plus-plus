cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
echo "=== fix3M done line (primary evidence) ==="
grep "\[done\]\|\[domains\]" runs/big/fix3M_s3840.log | tail -3
echo "=== fix7M run.json ==="
cat runs/big/fix7M_s3840/run.json | tr -d '\n' | head -c 400; echo
echo "=== shuf run.json ==="
cat runs/big/shuf3M_s3840/run.json | tr -d '\n' | head -c 300; echo