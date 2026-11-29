cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
echo "=== A tail ==="; tail -6 runs/big/fix3M_s3840.log
echo "=== B tail ==="; tail -6 runs/big/fix7M_s3840.log
echo "=== dmesg ==="; dmesg 2>/dev/null | tail -6
echo "=== host mem inside wsl ==="; free -m | head -3