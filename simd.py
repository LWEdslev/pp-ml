import time
import torch
import int32_simd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ------------------------
# Part 1: SIMD vs PyTorch int32/float32
# ------------------------
sizes = [1 << n for n in range(10, 14)]
times_torch_int = []
times_simd = []
times_torch_float = []
average_over = 3

for size in sizes:
    w_int = torch.randint(0, 2**30, (size, size), dtype=torch.int32).int().cpu()
    w2_int = torch.randint(0, 2**30, (size,), dtype=torch.int32).int().cpu()
    
    w_float = w_int.float()
    w2_float = w2_int.float()

    run_times_torch_int = []
    run_times_simd = []
    run_times_torch_float = []
    
    for _ in range(average_over):
        start = time.time()
        mv_simd = int32_simd.matvec_i32(w_int, w2_int)
        end = time.time()
        run_times_simd.append(end - start)
        
        start = time.time()
        mv_torch_int = torch.matmul(w_int, w2_int)
        end = time.time()
        run_times_torch_int.append(end - start)
        
        start = time.time()
        mv_torch_float = torch.matmul(w_float, w2_float)
        end = time.time()
        run_times_torch_float.append(end - start)
        
        assert torch.equal(mv_simd, mv_torch_int)

    times_simd.append(sum(run_times_simd) / average_over)
    times_torch_int.append(sum(run_times_torch_int) / average_over)
    times_torch_float.append(sum(run_times_torch_float) / average_over)

# ------------------------
# Part 2: A(Tx) fixed-point multiplication
# ------------------------
p = (1 << 31) - 1
f = 1 << 10

def a_t_tensors_like(x: torch.Tensor, p: int, k: int, bias=False):
    shape_a = x.shape[0], k
    shape_t = k, x.shape[1]
    if bias:
        shape_t = k, (x.shape[1]+1)
    a = torch.randint(low=0, high=p, size=shape_a, dtype=torch.int32, device=x.device)
    t = torch.randint(low=0, high=p, size=shape_t, dtype=torch.int32, device=x.device)
    return a, t

k_dict = {}
ks = [100, 300, 650, 1000]
for k in ks:
    k_dict[k] = []
    for i in range(10, 14):  # same sizes as Part 1
        size = 1 << i
        w = torch.randn(size, size)
        
        x = torch.randn(size)
        x = torch.round(x * f).int() % p

        a, t = a_t_tensors_like(w, p, k)
        average_over = 3

        times = []
        for _ in range(average_over):
            start = time.time()
            tx_simd = int32_simd.matvec_i32_to_i64(t, x.t()) % p
            atx_simd = (int32_simd.matvec_i32_to_i64(a, tx_simd.int()).t() % p).int() 
            end = time.time()
            times.append(end - start)
            
            tx_torch = torch.matmul(t.long(), x.t().long()) % p
            atx_torch = torch.matmul(a.long(), tx_torch).t() % p
            
            assert torch.equal(atx_simd, atx_torch) 
             

        avg_time = sum(times) / average_over
        k_dict[k].append((size, avg_time))

# ------------------------
# Plot everything on one figure
# ------------------------
plt.figure(figsize=(14, 7))

# Part 1 curves
plt.plot(sizes, times_simd, marker='o', label='SIMD int32')
plt.plot(sizes, times_torch_int, marker='s', label='PyTorch int32')
plt.plot(sizes, times_torch_float, marker='^', label='PyTorch float32')

# Part 2 curves (A(Tx)) for each k
for k, times in k_dict.items():
    sizes_k, durations_k = zip(*times)
    plt.plot(sizes_k, durations_k, marker='x', label=f'A(Tx) k={k}')

plt.xlabel('Matrix size (n x n)')
plt.ylabel('Time (seconds)')
plt.title('Matrix-Vector Multiplication: SIMD / PyTorch / A(Tx) fixed-point')
plt.xticks(sizes, [str(s) for s in sizes])
plt.grid(True)
plt.legend()
plt.show()
