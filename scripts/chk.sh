cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
echo "--- procs ---"; ps -eo pid,etimes,rss,cmd | grep "[s]tpp.pretrain" | awk '{printf "pid=%s %ss rss=%dMB\n",$1,$2,$3/1024}'
echo "--- shuf log tail ---"; grep -E "^\[|resume" runs/big/shuf3M_s3840.log | tail -4
echo "--- shuf7 log tail ---"; grep -E "^\[|resume" runs/big/shuf7M_s3840.log 2>/dev/null | tail -2
echo "--- fixarms (shuf lines) ---"; grep shuf fixarms.log