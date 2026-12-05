| mode  | load    | KV blocks / size | TTFT    | decode step | single e2e  | 600in/300out | 32-req throughput | peak torch alloc |
|-------|---------|------------------|---------|-------------|-------------|--------------|-------------------|------------------|
| eager | 10.16 s | 156 / 4.27 GiB   | 58.5 ms | 26.43 ms    | 44.5 tok/s  | 6.47 s       | 688.9 tok/s       | 5.65 GiB         |
| graph | 14.37 s | 133 / 3.64 GiB   | 53.0 ms | 7.23 ms     | 135.2 tok/s | 2.42 s       | 1440.5 tok/s      | 5.02 GiB         |
