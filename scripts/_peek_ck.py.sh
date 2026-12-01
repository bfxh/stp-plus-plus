#!/usr/bin/env bash
cd /mnt/c/Users/lbx13/Doubao/chats/2026-11-24/new-chat-7/stp-plus-plus
grep -n "ckpt_every\|torch.save\|ck.pt\|def save" stpp/pretrain.py | head -20
echo ===
sed -n "/step % cfg.ckpt_every/,+12p" stpp/pretrain.py