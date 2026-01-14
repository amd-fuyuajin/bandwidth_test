import torch
import triton
import triton.language as tl
import time
from datetime import datetime
import numpy as np
import pandas as pd
from typing import Optional
import sklearn as sk
from pathlib import Path


@triton.jit
def measure_bandwidth_kernel(
    input_ptr,
    output_ptr,
    n_elements,
    load_iterations: tl.constexpr,
    ops_iterations: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offset = tl.arange(0, BLOCK_SIZE)
    input_blk_ptr = input_ptr + (pid.to(tl.int64) * n_elements)
    output_blk_ptr = output_ptr + (pid.to(tl.int64) * BLOCK_SIZE)
    val_sum = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    # load all elements from the input for some number of iterations
    for i in range(load_iterations):
        for start_idx in tl.range(0, n_elements, BLOCK_SIZE):
            batch_offset = start_idx + offset
            mask = batch_offset < n_elements
            # val = tl.load(input_ptr + batch_offset, mask=mask, other=0.0, volatile=True)
            val = tl.load(input_blk_ptr + batch_offset, mask=mask, other=0.0, volatile=True)
            val_sum += val
    for j in range(ops_iterations):
        for _ in tl.range(0, n_elements, BLOCK_SIZE):
            val_sum += 1.0
    tl.store(output_blk_ptr + offset, val_sum)

def run_one_config(
    stream_elems: int,
    load_iters: int,
    BLOCK_SIZE: int = 1024,
    ops_iters: int = 0,
    n_repeat: Optional[int] = None,
    num_warps: int = 4,
    num_stages: int = 1,
    num_cu: int = 304,
    grid_multiplier: int = 4,
):
    device = torch.device("cuda")
    num_cu = num_cu
    grids = num_cu * grid_multiplier
    assert stream_elems % BLOCK_SIZE == 0, "stream_elems must be multiple of BLOCK_SIZE"
    assert BLOCK_SIZE in [64, 128, 256, 512, 1024, 2048], "BLOCK_SIZE must be one of [64, 128, 256, 512, 1024, 2048]"
    # x = torch.arange(n_elements, device=device).to(torch.float32)
    x = torch.randn((grids, stream_elems), device=device, dtype=torch.float32)
    y = torch.empty((grids, BLOCK_SIZE), device=device, dtype=torch.float32)

    # data type is float32
    stream_bytes = stream_elems * 4 
    # if n_repeat is not set, calcuate it based on data size
    if n_repeat is None:
        if stream_bytes >= 256 * 1024 * 1024:
            n_repeat = 4
        elif stream_bytes >= 32 * 1024 * 1024:
            n_repeat = 10
        elif stream_bytes >= 4 * 1024 * 1024:
            n_repeat = 20
        else:
            n_repeat = 40
    
    n_warmup = max(3, n_repeat // 4)
    for _ in range(n_warmup):
        measure_bandwidth_kernel[(grids,)](
            x, y, stream_elems, 
            load_iterations=load_iters,
            ops_iterations=ops_iters,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
            num_stages=num_stages
        )
    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    total_ms = 0.0
    for _ in range(n_repeat):
        start_event.record()
        measure_bandwidth_kernel[(grids,)](
            x, y, stream_elems, 
            load_iterations=load_iters,
            ops_iterations=ops_iters,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
            num_stages=num_stages
        )
        end_event.record()
        torch.cuda.synchronize()
        total_ms += start_event.elapsed_time(end_event)

    avg_ms = total_ms / n_repeat

    # --------------------------
    # Bytes accounting
    # --------------------------
    loaded_btyes = stream_bytes * load_iters * grids
    stored_bytes = BLOCK_SIZE * 4 * grids
    total_bytes = loaded_btyes + stored_bytes

    # This is observed bandwidth across all the compute units in GB/s
    # multiple runs with different load iterations will be used for linear regression to estimate the actual bandwidth
    total_bw = (total_bytes / (avg_ms / 1000.0)) / 1e9

    print(
        f"stream_elements={stream_elems} ({stream_bytes/1024:.1f} KB), n_repeat={n_repeat}, "
        f"BLOCK={BLOCK_SIZE}, grids={grids}, "
        f"LOAD_ITERS={load_iters}, OP_ITERS={ops_iters}, "
        f"avg_ms={avg_ms:.4f}, total_BW={total_bw:.2f} GB/s"
    )

    results = {
        "stream_elements": stream_elems,
        "num_warps": num_warps,
        "num_stages": num_stages,
        "block_size": BLOCK_SIZE,
        "grid_programs": grids,
        "load_iters": load_iters,
        "ops_iters": ops_iters,
        "n_repeat": n_repeat,
        "avg_ms": avg_ms,
        "total_BW_GBs": total_bw,
    }

    return results    

def compute_bandwidth(df: pd.DataFrame, output_file: str) -> pd.DataFrame:
    data = []
    for gp in df.groupby("stream_elements"):
        stream_elems = gp[0]
        df1 = gp[1]
        grids = df1["grid_programs"].to_list()[0]
        # linear regression
        lr = sk.linear_model.LinearRegression()
        # fit the model
        x = df1[["load_iters"]]
        y = df1["avg_ms"]
        lr.fit(x, y)
        load_ms = lr.coef_[0]
        intercept = lr.intercept_
        r2 = lr.score(x, y)
        data.append({
            "stream_elements": stream_elems,
            "stream_KB": stream_elems * 4 / 1024,
            "stream_MB": stream_elems * 4 / 1024 / 1024, 
            "load_ms_per_iter": load_ms,
            "intercept_ms": intercept,
            "r2": r2,
            "bandwidth (GB/s)": grids * stream_elems * 4 / load_ms / 1e6,
        })
    result_df = pd.DataFrame(data)
    print(result_df)
    result_df.to_csv(output_file, index=False)
    return result_df

def run_benchmark(
        test_name: str = "mi300x_bw_test",
        num_cu: int = 304,
        grid_multiplier: int = 4,
        num_warps: int = 4,
        block_size: int = 1024):
    
    BLOCK_SIZE = block_size
    n_repeat = 200

    results_dir = Path("./results")
    if not results_dir.exists():
        results_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file_detail = results_dir / f"{test_name}_block{BLOCK_SIZE}_details_{timestamp}.csv"
    output_file_summary = results_dir / f"{test_name}_block{BLOCK_SIZE}_summary_{timestamp}.csv"

    stream_elems_sweep = np.array(
        list(range(1, 16)) +
        list(range(16, 100, 4)) + 
        # list(range(128, 1024, 128)) + 
        [100]
    ) * BLOCK_SIZE
    stream_elems_sweep = stream_elems_sweep.tolist()
    data = []
    for stream_elems in stream_elems_sweep:
        for i in [50, 100, 150, 200, 250]:
            if stream_elems >= 8 * 1024:
                load_iters = i // 5
            else:
                load_iters = i

            result = run_one_config(
                stream_elems = stream_elems,
                load_iters = load_iters,
                BLOCK_SIZE = BLOCK_SIZE,
                ops_iters = 0,
                n_repeat = n_repeat,
                num_warps = num_warps,
                num_stages = 1,
                num_cu = num_cu,
                grid_multiplier = grid_multiplier,
            )
            data.append(result)
    df = pd.DataFrame(data)
    df.to_csv(output_file_detail, index=False)
    compute_bandwidth(df, output_file_summary)



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Bandwidth test tool")
    subparsers = parser.add_subparsers(dest="command", required=True, help="Available commands")

    # "run" subcommand - run one config
    run_parser = subparsers.add_parser("run", help="Run a single configuration")
    run_parser.add_argument("--stream-elements", type=int, default=1024)
    run_parser.add_argument("--load-iterations", type=int, default=10)
    run_parser.add_argument("--ops-iterations", type=int, default=0)
    run_parser.add_argument("--block-size", type=int, default=1024)
    run_parser.add_argument("--num-warps", type=int, default=4)
    run_parser.add_argument("--num-stages", type=int, default=1)
    run_parser.add_argument("--num-cu", type=int, default=304, help="number of compute unit")
    run_parser.add_argument("--grid-multiplier", type=int, default=4)
    run_parser.add_argument("--num-repeat", type=int, default=100)

    # "benchmark" subcommand - run sweep
    benchmark_parser = subparsers.add_parser("benchmark", help="Run benchmark sweep")
    benchmark_parser.add_argument("--test-name", type=str, required=True, help="Name for the benchmark test")
    benchmark_parser.add_argument("--num-cu", type=int, default=304, help="number of compute unit")
    benchmark_parser.add_argument("--grid-multiplier", type=int, default=4)
    benchmark_parser.add_argument("--num-warps", type=int, default=4)
    benchmark_parser.add_argument("--block-size", type=int, default=1024)

    args = parser.parse_args()
    
    print("Args:", args)

    if args.command == "benchmark":
        run_benchmark(
            test_name=args.test_name,
            num_cu=args.num_cu,
            grid_multiplier=args.grid_multiplier,
            num_warps=args.num_warps,
            block_size=args.block_size
        )
    elif args.command == "run":
        run_one_config(
            stream_elems=args.stream_elements,
            load_iters=args.load_iterations,
            BLOCK_SIZE=args.block_size,
            ops_iters=args.ops_iterations,
            n_repeat=args.num_repeat,            
            num_warps=args.num_warps,
            num_stages=args.num_stages,
            num_cu=args.num_cu,
            grid_multiplier=args.grid_multiplier,
        )