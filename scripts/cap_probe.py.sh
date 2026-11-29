export PATH=/home/lbx13/stpenv/bin:/usr/local/bin:/usr/bin:/bin
/home/lbx13/stpenv/bin/python - <<'PY'
import torch
torch.cuda.init()
print('free/total at start: %.0f / %.0f MiB' % (torch.cuda.mem_get_info()))
chunks=[]
i=0
try:
    while i < 40:
        chunks.append(torch.empty(256*1024*1024, dtype=torch.uint8, device='cuda'))  # 256 MiB
        i+=1
except torch.OutOfMemoryError as e:
    print('OOM after %d x 256MiB = %d MiB' % (i, i*256))
print('mem_get_info now:', ['%.0f'%x for x in torch.cuda.mem_get_info()])
print('peak allocated MiB: %.0f' % (torch.cuda.max_memory_allocated()/2**20))
PY