"""Measure fixed-shape training changes against the real capacity workload."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
import ctypes
from datetime import timedelta
import json
import os
from pathlib import Path
import time

from safetensors.torch import load_file
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right
from torch.profiler import ProfilerActivity, profile
from torch.utils._python_dispatch import TorchDispatchMode

import native_reader_capacity as cap
import native_reader_model as reader


class MixedBLAS(TorchDispatchMode):
    """Use hipBLASLt for weight gradients and FFN down projections."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.aten.mm.default:
            a, b = args[:2]
            weight_gradient = a.stride(0) == 1 and a.size(1) >= 1000 and a.size(0) <= 1216
            down_projection = a.size(1) in (576, 608) and b.size(1) == 192 and b.stride(0) == 1
            if a.dtype == torch.bfloat16 and (weight_gradient or down_projection):
                torch.backends.cuda.preferred_blas_library("cublaslt")
                try:
                    return func(*args, **kwargs)
                finally:
                    torch.backends.cuda.preferred_blas_library("cublas")
        return func(*args, **kwargs)


@contextmanager
def grouped_weight_gradients(*, all_projections=False):
    """Compute independent linear weight gradients in strided batched GEMMs."""
    original_linear = F.linear
    original_backward = cap.backward
    pending = defaultdict(list)

    class DeferredLinear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight):
            source = x.to(torch.bfloat16)
            matrix = weight.to(torch.bfloat16)
            ctx.save_for_backward(source, matrix, weight)
            ctx.input_dtype = x.dtype
            return original_linear(source, matrix)

        @staticmethod
        def backward(ctx, grad):
            source, matrix, weight = ctx.saved_tensors
            inputs = source.reshape(-1, source.size(-1))
            outputs = grad.reshape(-1, grad.size(-1))
            pending[(inputs.shape, outputs.shape)].append((weight, inputs, outputs))
            grad_x = (outputs @ matrix).view(source.shape).to(ctx.input_dtype)
            return grad_x, None

    def linear(x, weight, bias=None):
        eligible = weight.shape == (192, 192) or (all_projections and weight.size(0) != cap.SHAPE.vocab)
        if bias is None and eligible and torch.is_autocast_enabled():
            return DeferredLinear.apply(x, weight)
        return original_linear(x, weight, bias)

    def backward(net, skip, batch, labels, positions, weights, *, capture=False, normalizer=None, clip=True):
        loss = original_backward(net, skip, batch, labels, positions, weights, capture=capture,
                                 normalizer=normalizer, clip=False)
        with torch.no_grad():
            for group in pending.values():
                parameters, activations, gradients = zip(*group, strict=True)
                inputs = torch.stack(activations)
                outputs = torch.stack(gradients)
                gradients = torch.bmm(outputs.transpose(1, 2), inputs).float().unbind()
                if capture:
                    torch._foreach_copy_([param.grad for param in parameters], gradients)
                else:
                    for param, grad in zip(parameters, gradients, strict=True):
                        param.grad = grad
        pending.clear()
        if clip:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        return loss

    F.linear = linear
    cap.backward = backward
    try:
        yield
    finally:
        F.linear = original_linear
        cap.backward = original_backward


def rms_bf16(x, weight):
    scale = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5)
    return (x * scale * weight).to(torch.bfloat16)


def residual_rms_bf16(x, delta, weight):
    updated = x + delta
    return updated, rms_bf16(updated, weight)


def swiglu(projected):
    gate, up = projected.chunk(2, dim=-1)
    return F.silu(gate) * up


class FusedForward(nn.Module):
    """Compile repeated regions of the full-depth prefill used for training."""

    def __init__(self, net, *, compact=False, preserve_casts=False, cross_layer_norm=False, static_shapes=False):
        super().__init__()
        self.net = net
        self.compact = compact
        self.cross_layer_norm = cross_layer_norm
        options = dict(fullgraph=True, dynamic=not static_shapes,
                       options={"triton.cudagraphs": False, "emulate_precision_casts": preserve_casts})
        self.rms = torch.compile(rms_bf16, **options)
        self.residual_rms = torch.compile(residual_rms_bf16, **options)
        self.rotate = torch.compile(reader.rotate, **options)
        self.swiglu = torch.compile(swiglu, **options)

    def memory(self, projection, norm, cos, sin):
        b, t, _ = norm.shape
        s = self.net.s
        k, v = (value.reshape(b, t, s.kv_heads, s.dim).transpose(1, 2)
                for value in projection(norm).chunk(2, dim=-1))
        return self.rotate(k, cos, sin), v

    def forward(self, ids, skip, *, output_positions):
        if skip:
            raise ValueError("This benchmark compiles the complete Reader path")
        s = self.net.s
        b, t = ids.shape
        x = self.net.embed(ids)
        cos, sin = self.net.cos[:t].bfloat16(), self.net.sin[:t].bfloat16()
        attention_bias = None
        if self.cross_layer_norm:
            norm = self.rms(x, self.net.blocks[0].attn_norm.weight)
        for i, block in enumerate(self.net.blocks):
            if not self.cross_layer_norm:
                norm = self.rms(x, block.attn_norm.weight)
            if i == s.split:
                bank = self.memory(self.net.bank_proj, norm, cos, sin)
                if self.compact:
                    # The bank still contains the whole prefix. Only the supervised
                    # suffix queries and their residual paths enter the Reader.
                    prefix = t - output_positions.numel()
                    x = x[:, prefix:].contiguous()
                    norm = norm[:, prefix:].contiguous()
                    cos, sin = cos[prefix:], sin[prefix:]
                    attention_bias = causal_lower_right(t - prefix, t)
                    t -= prefix
            k, v = bank if block.kv is None else self.memory(block.kv, norm, cos, sin)
            q = block.q(norm).reshape(b, t, s.heads, s.dim).transpose(1, 2)
            q = self.rotate(q, cos, sin)
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_bias,
                                                       is_causal=attention_bias is None, enable_gqa=True)
            x, ffn_norm = self.residual_rms(x, block.out(attended.transpose(1, 2).reshape(b, t, s.width)),
                                            block.ffn_norm.weight)
            delta = block.down(self.swiglu(block.gate_up(ffn_norm)))
            if self.cross_layer_norm and i + 1 < s.layers:
                x, norm = self.residual_rms(x, delta, self.net.blocks[i + 1].attn_norm.weight)
            else:
                x = x + delta
        if not self.compact:
            x = x.index_select(1, output_positions)
        return F.linear(self.rms(x, self.net.final.weight), self.net.embed.weight)


def load_batch(x, y, select, weights, device, rank=0, world=1):
    normalizer = ()
    if world > 1:
        shard, scale = cap.local_batch(rank, world, y, weights)
        x, y = x[shard], y[shard]
        weights = None if weights is None else weights[shard]
        normalizer = (scale,)
    positions = torch.arange(x.shape[1], device=device)[select]
    return (torch.as_tensor(x.copy(), device=device), torch.as_tensor(y.copy(), device=device),
            positions, None if weights is None else torch.as_tensor(weights.copy(), device=device), *normalizer)


def batches(db, seed, device, rank=0, world=1):
    counts = Counter()
    samples = {}
    for x, y, select, weights, _ in cap.update_batches(db, seed, 1, 125, "queries", 2, 1):
        key = (x.shape, weights is not None)
        counts[key] += 1
        if key not in samples:
            samples[key] = load_batch(x, y, select, weights, device, rank, world)
    return samples, counts


def metrics(net, sample):
    net.zero_grad(set_to_none=True)
    loss = cap.backward(net, (), *sample)
    gradients = torch.cat([param.grad.flatten() for param in net.parameters()])
    return loss.item(), gradients


def elapsed_ms(fn, count):
    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(count):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / count


def slowest_rank(value, device):
    if not dist.is_initialized():
        return value
    elapsed = torch.tensor(value, device=device)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return elapsed.item()


def roctx_trace(library, name, step):
    torch.cuda.synchronize()
    library.roctxRangePushA(name.encode("ascii"))
    try:
        step()
        torch.cuda.synchronize()
    finally:
        library.roctxRangePop()


def profile_gpu_step(step, repeats=3):
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for _ in range(repeats):
            step()
        torch.cuda.synchronize()
    totals = Counter()
    counts = Counter()
    for event in trace.events():
        if event.device_type.name == "CUDA" and not event.name.startswith("Optimizer.step#"):
            totals[event.name] += event.time_range.elapsed_us()
            counts[event.name] += 1
    if not counts:
        raise RuntimeError("Profiler did not return GPU kernel events")
    return [dict(name=name, milliseconds=total / (1000 * repeats), launches=counts[name] / repeats)
            for name, total in totals.most_common()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("baseline", "mixed-blas", "grouped-wgrad", "fused", "fused-mixed",
                                          "fused-compact", "fused-grouped", "fused-compact-grouped"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--replays", type=int, default=24)
    parser.add_argument("--train-exposure", action="store_true")
    parser.add_argument("--preserve-casts", action="store_true")
    parser.add_argument("--profile-kernels", type=Path)
    parser.add_argument("--roctx-case", type=int, choices=range(6),
                        help="Mark one warmed replay of the selected batch for rocprofv3")
    parser.add_argument("--cross-layer-norm", action="store_true")
    parser.add_argument("--group-all-gradients", action="store_true")
    parser.add_argument("--static-shapes", action="store_true")
    parser.add_argument("--bf16-reduce", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.profile_kernels and (world != 1 or torch.version.hip):
        parser.error("Use --profile-kernels on a single CUDA GPU, or --roctx-case with rocprofv3 on HIP")
    if args.roctx_case is not None and (world != 1 or not torch.version.hip or args.train_exposure):
        parser.error("--roctx-case runs a standalone trace on one HIP device")
    if args.bf16_reduce and world == 1:
        parser.error("--bf16-reduce requires multiple ranks")
    if (args.cross_layer_norm or args.static_shapes) and not args.method.startswith("fused"):
        parser.error("--cross-layer-norm and --static-shapes require a fused method")
    if args.group_all_gradients and "grouped" not in args.method:
        parser.error("--group-all-gradients requires grouped weight gradients")
    torch.set_num_threads(1)
    if args.static_shapes:
        # Each of the six batches reaches compiled regions before and after compaction.
        torch._dynamo.config.recompile_limit = max(64, torch._dynamo.config.recompile_limit)
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=4), device_id=device)
    torch.backends.cuda.preferred_blas_library("cublas")
    seed = 147
    db = cap.fact_table(37500, seed)
    samples, counts = batches(db, seed, device, rank, world)
    keys = sorted(samples)

    resume = None
    if args.checkpoint and args.checkpoint.suffix == ".pt":
        resume = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config = resume["config"]
        if (config["arm"], config["seed"], config["entities"]) != ("full36", seed, len(db)):
            raise ValueError("The resume checkpoint must match the 12 Mbit benchmark")
        state = resume["model"]
    else:
        state = load_file(str(args.checkpoint)) if args.checkpoint else cap.model("full36", seed).state_dict()
    base = cap.model("full36", seed).to(device)
    base.load_state_dict(state)
    net = base
    reference = {}
    if rank == 0 and args.method != "baseline" and args.roctx_case is None:
        global_samples = samples if world == 1 else batches(db, seed, device)[0]
        reference = {key: metrics(net, global_samples[key]) for key in keys}
    net.zero_grad(set_to_none=True)
    if args.method.startswith("fused"):
        compact = "compact" in args.method
        if compact:
            for x, _, positions, *_ in samples.values():
                suffix = torch.arange(x.size(1) - positions.numel(), x.size(1), device=device)
                if not torch.equal(positions, suffix):
                    raise ValueError("Reader compaction requires a contiguous supervised suffix")
        net = FusedForward(net, compact=compact, preserve_casts=args.preserve_casts,
                          cross_layer_norm=args.cross_layer_norm, static_shapes=args.static_shapes)
    scope = (MixedBLAS() if args.method == "mixed-blas" or args.method.endswith("-mixed") else
             grouped_weight_gradients(all_projections=args.group_all_gradients) if "grouped" in args.method else
             nullcontext())
    audit = []
    results = []
    traces = []
    exposure = None
    start = time.monotonic()
    with scope:
        opt = torch.optim.AdamW(net.parameters(), lr=.001, betas=(.9, .95), fused=True)
        runner = cap.CUDABackward(net, (), opt, data_parallel=world > 1, bf16_reduce=args.bf16_reduce)
        if args.roctx_case is not None:
            roctx = ctypes.CDLL("/opt/rocm/lib/librocprofiler-sdk-roctx.so")
            roctx.roctxRangePushA.argtypes = [ctypes.c_char_p]
            roctx.roctxRangePop.argtypes = []
            if resume:
                opt.load_state_dict(resume["optimizer"])
            key = keys[args.roctx_case]
            runner(*samples[key])
            graph, _, _ = next(iter(runner.graphs.values()))
            roctx_trace(roctx, "skipllm-backward", graph.replay)
            roctx_trace(roctx, "skipllm-optimizer", opt.step)
            print(json.dumps(dict(batch=key, steps=counts[key])), flush=True)
            return
        if args.method != "baseline":
            for key in keys:
                loss = runner(*samples[key])
                if world > 1:
                    loss = loss.detach().clone()
                    dist.all_reduce(loss)
                if rank == 0:
                    expected_loss, expected_grad = reference[key]
                    grads = torch.cat([param.grad.flatten() for param in net.parameters()])
                    reference_norm = expected_grad.norm()
                    error = float((grads - expected_grad).norm() / reference_norm)
                    cosine = float(torch.dot(grads, expected_grad) / (grads.norm() * reference_norm))
                    audit.append(dict(batch=key, loss_abs_error=abs(loss.item() - expected_loss),
                                      gradient_relative_l2=error, gradient_cosine=cosine,
                                      reference_gradient_norm=float(reference_norm)))
        for key in keys:
            sample = samples[key]

            def step():
                runner(*sample)
                opt.step()

            for _ in range(4):
                step()
            ms = slowest_rank(elapsed_ms(step, args.replays), device)
            results.append(dict(batch=key, steps=counts[key], step_ms=ms))
            if rank == 0:
                print(json.dumps(dict(method=args.method, **results[-1])), flush=True)
            if args.profile_kernels:
                traces.append(dict(**results[-1], kernels=profile_gpu_step(step)))
        if args.train_exposure:
            base.load_state_dict(state)
            train_round = 1
            if resume:
                opt.load_state_dict(resume["optimizer"])
                train_round = resume["exposure"] + 1
            else:
                opt.state.clear()
                opt.param_groups[0]["lr"] = .0001
            torch.cuda.synchronize()
            if world > 1:
                dist.barrier()
            tick = time.monotonic()
            updates = tokens = facts = 0
            for x, y, select, weights, supervised in cap.update_batches(db, seed, train_round, 125, "queries", 2, 1):
                runner(*load_batch(x, y, select, weights, device, rank, world))
                opt.step()
                updates += 1
                tokens += x.size
                facts += supervised
            torch.cuda.synchronize()
            seconds = slowest_rank(time.monotonic() - tick, device)
            exposure = dict(seconds=seconds, round=train_round, restored_optimizer=resume is not None,
                            input_tokens=tokens, fact_targets=facts, updates=updates,
                            tokens_per_second=tokens / seconds)
    max_gib = slowest_rank(torch.cuda.max_memory_allocated() / 2**30, device)
    if rank == 0:
        if exposure:
            exposure["recall"] = cap.evaluate(base, (), db, seed, "test", device, recall_only=True)["single"]
        if args.profile_kernels:
            cap.write_json(args.profile_kernels, dict(method=args.method, cases=traces))
        weighted = sum(row["step_ms"] * row["steps"] for row in results) / sum(counts.values())
        print(json.dumps(dict(method=args.method, device=torch.cuda.get_device_name(), torch=torch.__version__,
                              ranks=world, bf16_reduce=args.bf16_reduce, preserve_casts=args.preserve_casts,
                              cross_layer_norm=args.cross_layer_norm, group_all_gradients=args.group_all_gradients,
                              static_shapes=args.static_shapes,
                              checkpoint=str(args.checkpoint) if args.checkpoint else None, audit=audit,
                              batches=results, weighted_step_ms=weighted, exposure=exposure, max_gib=max_gib,
                              wall_seconds=time.monotonic() - start)), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
