cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
echo "=== A: lines around error ==="
grep -n "Traceback" runs/big/fix3M_s3840.log | tail -1
awk 'NR>=1 && /Traceback/{n=NR} END{}' runs/big/fix3M_s3840.log
tail -40 runs/big/fix3M_s3840.log | head -18
echo "=== B ==="
tail -40 runs/big/fix7M_s3840.log | head -18
echo "=== last step lines ==="
grep "ntp=" runs/big/fix3M_s3840.log | tail -2
grep "ntp=" runs/big/fix7M_s3840.log | tail -2