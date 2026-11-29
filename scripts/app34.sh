cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
cat docs/_sec337.md >> docs/SCALING.md && rm docs/_sec337.md
cat >> docs/PREREG.md <<'EOF'

## P-33.1 判决（2026-11-30 01:44 回填）

实测 CE **1.7836**，预注册区间 [1.770, 1.783] → **贴边未命中（差 0.0006）**。
实测边际 −0.0255 nats，定律预测 −0.0355，只兑现 72%。
但 1.7836 < 1.790（日程分支阈值）→「e=0.663 处无重复惩罚」成立，§33.3 第 3 条保留。
缺口来源已定量：余弦按 total_steps 拉伸，5760 跑的新增 1920 步只拿到
0.031 的平均学习率（3840 跑的后半段是 0.091）→ **步数不是充分统计量**。
EOF
grep -n "^### 33.7\|^### 33.8\|^## P-33.1 判决" docs/SCALING.md docs/PREREG.md