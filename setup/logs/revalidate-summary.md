| mode  | load    | KV blocks / size | TTFT    | decode step | single e2e  | 600in/300out | 32-req throughput | peak torch alloc |
|-------|---------|------------------|---------|-------------|-------------|--------------|-------------------|------------------|
| eager | 4.60 s  | 163 / 4.46 GiB   | 45.3 ms | 22.19 ms    | 44.2 tok/s  | 6.73 s       | 666.8 tok/s       | 5.83 GiB         |
| graph | 10.71 s | 133 / 3.64 GiB   | 53.3 ms | 8.07 ms     | 135.1 tok/s | 2.35 s       | 1447.4 tok/s      | 5.02 GiB         |
