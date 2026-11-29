cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
cat docs/_sec33.md >> docs/SCALING.md && rm docs/_sec33.md
cat >> docs/PREREG.md <<'EOF'

---

## R-32 判决（2026-11-30 回填）

- **P-32.1**：实测 Δ = −0.0312 ppl / −0.0051 nats（打散口径），
  落在预注册区间 [−0.04, +0.01] 内，但比点估计 −0.01 大 3×。
  机制改判：不是"多样性红利"，而是"消重复"——见 SCALING §33.2 的覆盖定律，
  该定律在完全没有为这两臂调参的情况下预测 −0.0275 / −0.0071 nats。
- **P-32.2**：因换了 test 尺子，原式 δppl −0.10 不可直接比较，改由 **P-33.1** 取代。

## P-33.1（先写死，2026-11-30 00:26 开跑）

`shuf7M_s5760`：U=17.81M、T=11.80M、e=0.663、T_eff=8.632M。

    预测 CE = 1.7735，ppl ≈ 5.891（与 shuf7M_s3840 同一份 test）

判据：CE ∈ [1.770, 1.783] → 覆盖定律在 e<1 延长线上成立、无重复惩罚；
CE > 1.79 → 5760 步的劣化来自 lr 日程而非重复，SCALING §33.3 第 3 条撤回。
EOF
grep -n "^## §33\|^## R-32\|^## P-33.1" docs/SCALING.md docs/PREREG.md