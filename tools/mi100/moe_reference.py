# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Time fused routes and 64-row grouped affine INT4 experts on gfx908.

Requires the external AITER and vLLM checkouts and the vLLM environment.
All strategies consume the same routes and produce FP16 values in original
route order. Grouped timings distinguish prepared plans from alignment
and grouping on every GPU graph replay.
"""

import argparse
import csv
import statistics
from pathlib import Path

import numpy as np
import torch
from aiter.ops.flydsl.kernels.gfx908_moe_gemm import moe_gemm
from aiter.ops.flydsl.kernels.gfx908_moe_smallm import moe_smallm
from aiter.ops.gemm_packed_native import pack_affine_weights
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)

EXPERTS = 64
WIDTH = 2048
HIDDEN = 128
ROUTES = 8
ROWS = 64
BATCH = 4


def weights(rng, n, k):
    codes = rng.integers(0, 16, size=(EXPERTS, n, k), dtype=np.uint8)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    shape = (EXPERTS, n, k // HIDDEN)
    natural = (
        torch.from_numpy(packed).cuda(),
        torch.full(shape, 1 / 64, dtype=torch.float16, device="cuda"),
        torch.full(shape, 8, dtype=torch.float16, device="cuda"),
    )
    vector = pack_affine_weights(*natural, vector=True, overlap=False)
    return codes.astype(np.float32) - 8, natural, vector


def reference(x, ids, gate_up, down):
    """CPU oracle with exact integer dots, rounded gate and requantized hidden."""
    result = np.empty((ids.size, WIDTH), dtype=np.float16)
    for expert in np.unique(ids):
        positions = np.flatnonzero(ids.ravel() == expert)
        source = x[positions // ROUTES].astype(np.float32)
        # The integer sums are small enough to be exactly representable in
        # FP32. A shared power-of-two scale makes grouping order immaterial.
        a = (source @ gate_up[expert].T) / (32 * 64)
        gate, up = np.split(a.astype(np.float16).astype(np.float64), 2, axis=1)
        silu = (gate / (1 + np.exp(-gate))).astype(np.float16)
        act = (silu * up).astype(np.float16).astype(np.float32)
        scale = np.maximum(np.max(np.abs(act), axis=1, keepdims=True) / 127, 1e-30)
        codes = np.rint(act / scale)
        result[positions] = (codes @ down[expert].T) * scale / 64
    return result


def graph(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
        fn()
    return capture


def measure(rng, tokens, pool, w13, w2):
    x = rng.integers(-7, 8, size=(tokens, WIDTH), dtype=np.int8)
    ids = np.stack([rng.choice(pool, ROUTES, replace=False) for _ in x]).astype(
        np.int32
    )
    expected = reference(x, ids, w13[0], w2[0])
    xt = torch.from_numpy(x).cuda()
    xs = torch.full((tokens, WIDTH // HIDDEN), 1 / 32, device="cuda")
    sums = xt.view(tokens, -1, HIDDEN).sum(2, dtype=torch.int32)
    routes = torch.from_numpy(ids).cuda()

    def align():
        return moe_align_block_size(routes, ROWS, EXPERTS, pad_sorted_ids=True)

    plan = align()
    padded = int(plan[2].item())
    required = sum(
        ((int(count) + ROWS - 1) // ROWS) * ROWS
        for count in np.bincount(ids.ravel(), minlength=EXPERTS)
    )
    if padded != required:
        raise ValueError("unexpected route padding")
    shape = (ids.size, WIDTH)
    out = torch.empty(shape, device="cuda", dtype=torch.float16)
    hidden = torch.empty((ids.size, HIDDEN), device="cuda", dtype=torch.int8)
    scales = torch.empty((ids.size, 1), device="cuda")
    totals = torch.empty_like(scales, dtype=torch.int32)

    def grouped(mapping):
        moe_gemm(
            xt,
            xs,
            sums,
            *w13[1],
            mapping,
            topk=ROUTES,
            down=False,
            limit=None,
            out=hidden,
            ys=scales,
            ysum=totals,
        )
        moe_gemm(
            hidden,
            scales,
            totals,
            *w2[1],
            mapping,
            topk=ROUTES,
            down=True,
            limit=None,
            out=out,
            ys=scales,
            ysum=totals,
        )

    def fused():
        moe_smallm(xt, xs, sums, routes, *w13[2], *w2[2], out=out)

    variants = {
        "fused": graph(fused),
        "prepared": graph(lambda: grouped(plan)),
        "dynamic": graph(lambda: grouped(align())),
    }
    times = {k: [] for k in variants}
    answers = {}
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    for leg, name in enumerate((*variants, *reversed(variants))):
        launch = variants[name].replay
        out.fill_(float("nan"))
        launch()
        initial = out.cpu().numpy()
        for _ in range(12):
            start.record()
            for _ in range(BATCH):
                launch()
            stop.record()
            stop.synchronize()
            times[name].append(start.elapsed_time(stop) * 1000 / BATCH)
        actual = out.cpu().numpy()
        if not (
            np.isfinite(actual).all()
            and np.array_equal(initial, actual)
            and np.array_equal(answers.setdefault(name, actual), actual)
        ):
            raise ValueError(f"unstable {name} at leg {leg}")
    for name in variants:
        error = answers[name].astype(np.float64) - expected
        yield {
            "tokens": tokens,
            "expert_pool": pool,
            "active_experts": len(np.unique(ids)),
            "routes": ids.size,
            "padded": padded,
            "strategy": name,
            "median_us": round(statistics.median(times[name]), 3),
            "different_from_fused": int(
                np.count_nonzero(answers[name] != answers["fused"])
            ),
            "max_abs_cpu": float(np.max(np.abs(error))),
            "relative_l2_cpu": float(
                np.linalg.norm(error) / np.linalg.norm(expected.astype(np.float64))
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(908)
    if "gfx908" not in torch.cuda.get_device_properties(0).gcnArchName:
        parser.error("expected gfx908")
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        args.output.open("x", newline="") as stream,
    ):
        w13 = weights(rng, 2 * HIDDEN, WIDTH)
        w2 = weights(rng, WIDTH, HIDDEN)
        writer = None
        for tokens in (1, 16, 64, 256, 512):
            for pool in (ROUTES, EXPERTS):
                for row in measure(rng, tokens, pool, w13, w2):
                    if writer is None:
                        writer = csv.DictWriter(
                            stream, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()


if __name__ == "__main__":
    main()
