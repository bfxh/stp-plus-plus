cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
for t in shuf3M_s3840 shuf7M_s3840 fix3M_s3840 fix7M_s3840; do
  echo "--- $t ---"
  ls -la runs/big/$t/ 2>/dev/null | head -4
done
echo "=== done lines in logs ==="
grep -h "[done]" runs/big/shuf3M_s3840.log runs/big/shuf7M_s3840.log 2>/dev/null
echo "=== corpora ==="
md5sum /mnt/f/aiwork/mc_shuf3M/test_b512.npy /mnt/f/aiwork/mc_shuf7M/test_b512.npy 2>/dev/null
ls -la /mnt/f/aiwork/mc_shuf3M/ /mnt/f/aiwork/mc_shuf7M/ 2>/dev/null | grep -E "train_b512|meta"