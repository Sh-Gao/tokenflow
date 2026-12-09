# SPDX-License-Identifier: Apache-2.0
"""TokenFlow 根据用户还够读多久来调度流式生成。

从 update 读起。它先选出近期要照顾的请求（工作集），再选本时间片上 GPU
的请求。checkpoint 和 advance_load 分别负责把生成历史的 KV 写回 CPU 和载回 GPU。
KV 是注意力层为历史 token 保存的键和值，复用它可以省去重新计算前缀的时间。
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class BufferState:
    """记录一个请求的虚拟缓冲。tokens 是估计尚未被用户读掉的数量，produced 是累计生成量。"""

    tokens: float = 0.0
    produced: int = 0
    arrival: int = 0  # 首次见到请求的序号，用于按到达顺序打破平局。
    stall_seconds: float = 0.0  # 当前连续断流（余额耗尽且无新产出）的累计秒数。

    def update(self, produced: int, speed: float, elapsed: float):
        # 首 token 到达后，按真实经过的秒数扣除消费量，暂停生成的请求也照常扣。
        # 例如原有 10 个，按 20 个/秒读了 0.25 秒，又新生成 2 个，余额就是 7。
        delta = produced - self.produced
        if self.produced:
            drain = elapsed * speed
            if delta == 0 and elapsed > 0 and self.tokens < drain:
                dry = elapsed - (self.tokens / speed if self.tokens > 0 else 0.0)
                if dry > 0.0:
                    self.stall_seconds += dry
            self.tokens = max(self.tokens - drain, 0.0)
        # produced 取自 len(req.output_ids)，即使暂停后恢复也只加两次读取之间的新增量。
        # 假如上次为 100、本次为 101，只给余额加 1。已经读空的那段时间不会形成欠账。
        self.tokens += delta
        if delta > 0 and self.tokens > 0:
            self.stall_seconds = 0.0
        self.produced = produced


def working_set_size(memory_tokens, mean_tokens, running, relaxation, maximum):
    """用 GPU 可容纳的 KV token 数除以平均上下文长度，再按当前运行数放缓扩张。"""
    static = min(maximum, max(1, int(memory_tokens / mean_tokens)))
    # 静态能放 16 个、正在跑 8 个、系数为 0.5，本轮就以 12 个为目标。
    scheduled = max(1, math.floor(static - relaxation * max(static - running, 0)))
    return static, scheduled


class TokenFlow:
    def __init__(self, config, tree_cache, memory_tokens, page_size):
        # interval 的单位是秒，output_speed 的单位是 token/秒，两者相乘是一个时间片的消费量。
        self.interval = config.tokenflow_interval
        self.output_speed = config.tokenflow_output_speed
        self.conservativeness = config.tokenflow_buffer_conservativeness
        self.relaxation = config.tokenflow_working_set_lambda
        self.gamma = config.tokenflow_buffer_penalty
        self.checkpoint_threshold = config.tokenflow_checkpoint_threshold
        self.maximum = config.max_running_requests or tree_cache.req_to_token_pool.size
        if (
            not all(
                math.isfinite(x) and x > 0
                for x in (
                    self.interval,
                    self.output_speed,
                    self.conservativeness,
                    self.gamma,
                )
            )
            or not 0 <= self.relaxation <= 1
            or self.conservativeness < 1
            or self.checkpoint_threshold < 1
        ):
            raise ValueError(
                "Invalid TokenFlow time, speed, safety, utility or checkpoint parameters"
            )
        self.tree_cache = tree_cache
        self.memory_tokens = memory_tokens
        self.page_size = page_size
        # states 跟踪仍活跃请求的虚拟缓冲。members 是近期服务的工作集，可含暂停请求。
        # allowed 存本片选中的 ID。实际留在 GPU 上的请求还要看 Scheduler 的 running_batch。
        self.states: dict[str, BufferState] = {}
        self.members: set[str] = set()
        self.allowed: set[str] = set()
        # 每个值是本片预计达到的累计输出长度，只用于预留显存。过载时用原生完整预算。
        self.output_limits: dict[str, int] | None = {}
        self.decode_reserve = math.ceil(self.interval / 0.02)
        self.last_update = time.monotonic()
        self.last_schedule = -math.inf
        self.arrivals = 0
        # 短滑窗里每条样本是「处理量、秒数」。模型速度和双向搬运速度分别估算。
        self.decode_samples = deque(maxlen=32)
        # 记录已完成请求的最终上下文长度与输出长度，用于稳态工作集与生命周期 KV 准入估计。
        self.completed_lengths = deque(maxlen=32)
        self.completed_outputs = deque(maxlen=32)
        self.prefill_samples = deque(maxlen=32)
        self.transfer_samples = {k: deque(maxlen=32) for k in ("load", "write")}
        self.seen_acks = {"write": {}, "load": {}}
        self.forward_start = None
        self.forward_tokens = 0
        # Overlap 模式下可能已发射下一批而前一批尚未 end_forward，用 FIFO 精确配对。
        self.pending_forwards = deque()
        self.service_samples = deque(maxlen=128)
        self.last_result = None
        self.urgent = set()
        self.running_tails = {}
        self.fcfs = False  # 需求超过实测供给时，工作集里的请求按到达顺序运行。
        # preload_event 只跟踪主动分段载回的那一段。windows 则保存模型批的设备计时，
        # 等后续轮询拿到实测值，用于预测下一批能并行写回多少 KV。
        self.preload_event = None
        self.windows = deque()
        self.gpu_samples = {"decode": deque(maxlen=32), "prefill": deque(maxlen=32)}
        cc = tree_cache.cache_controller
        # 运行时先排队，到模型开始计算时才发给写回流。首次加载预算为一页。
        cc.tokenflow_write_budget = 0
        cc.tokenflow_load_chunk = page_size
        cc.tokenflow_states = self.states
        cc.tokenflow_retiring = set()
        cc.tokenflow_owner = None
        # 各段可独立回收，合批写回的段共用完成事件。段长按整页对齐。
        cc.tokenflow_segment = max(page_size, 256 // page_size * page_size)

    def speed(self, req):
        """取请求声明的阅读速度，未填写时用服务端默认值。"""
        return (req.sampling_params.custom_params or {}).get(
            "output_speed", self.output_speed
        )

    def begin_forward(self, batch):
        # prefill 一次处理一段输入，decode 通常每条请求产出一个 token，计数口径不同。
        start = time.monotonic()
        tokens = (
            batch.extend_num_tokens
            if batch.forward_mode.is_extend()
            else len(batch.reqs)
        )
        self.forward_start = start
        self.forward_tokens = tokens
        self.pending_forwards.append((start, tokens))

    def end_forward(self, batch):
        # elapsed 计本批跨度，cycle 还包含两批之间的调度和切换。
        # Overlap 模式下用 FIFO 与 result_queue 一一配对，并取 min(elapsed, cycle) 剔除排队重叠。
        now = time.monotonic()
        if len(self.pending_forwards) > 1:
            start, tokens = self.pending_forwards.popleft()
        elif self.pending_forwards:
            _, tokens = self.pending_forwards.popleft()
            start = self.forward_start
        else:
            start, tokens = self.forward_start, self.forward_tokens
        elapsed = now - start
        cycle = now - (self.last_result or start)
        self.last_result = now
        step_time = elapsed if elapsed < cycle else cycle
        # 每个周期记录 (decode 时间, 总时间)。例如一次 decode 花 0.1 秒，
        # 紧接的一次 prefill 花 0.3 秒，两者合计只有四分之一的时间在持续产出 decode token。
        self.service_samples.append(
            (step_time if batch.forward_mode.is_decode() else 0, cycle)
        )
        if batch.forward_mode.is_decode():
            self.decode_samples.append((len(batch.reqs), step_time))
        elif batch.forward_mode.is_extend() and tokens:
            self.prefill_samples.append((tokens, step_time))

    def _decode_linear_fit(self):
        """纯浮点最小二乘拟合 (mean_x, mean_y, slope)，避免 statistics.mean 构造 Fraction。"""
        samples = self.decode_samples
        if not samples:
            return 0.0, 0.02, 0.0  # 冷启动先按 20 毫秒一步，收到实测样本后替换。
        k = len(samples)
        sum_x = 0.0
        sum_y = 0.0
        for x, y in samples:
            sum_x += x
            sum_y += y
        n = sum_x / k
        mean = sum_y / k
        variance = 0.0
        cov = 0.0
        for x, y in samples:
            dx = x - n
            variance += dx * dx
            cov += dx * (y - mean)
        # 所有样本批大小相同时直接用均值。限制斜率非负，避免把大批预测得更快。
        slope = cov / variance if variance > 0.0 and cov > 0.0 else 0.0
        return n, mean, slope

    def decode_seconds(self, size):
        """用近期批大小和步耗时拟合直线，估计 size 个请求合跑一步需要多少秒。"""
        n, mean, slope = self._decode_linear_fit()
        return max(0.001, mean + slope * (size - n))

    def prefill_seconds(self, tokens):
        """用总耗时除以总 token 数，估计重算一段前缀的代价。冷启动按 0.2 毫秒/token。"""
        per_token = (
            sum(t for _, t in self.prefill_samples)
            / sum(n for n, _ in self.prefill_samples)
            if self.prefill_samples
            else 0.0002
        )
        return tokens * per_token

    def observe_transfers(self):
        # 模型计算完成即可采样，写回完成由下方的 ACK 队列独立跟踪。
        cc = self.tree_cache.cache_controller
        while self.windows:
            start, end, kind, units = self.windows[0]
            if not end.query():
                break
            self.windows.popleft()
            seconds = start.elapsed_time(end) / 1000
            self.gpu_samples[kind].append((units, seconds))
        # ACK 是缓存控制器的完成记录。同一记录可能在队列中停留多轮，只采样一次。
        for direction, samples in self.transfer_samples.items():
            seen = {}
            for ack in getattr(cc, f"ack_{direction}_queue"):
                if ack.timing_enabled and ack.finish_event.query():
                    key = id(ack.finish_event)
                    seen[key] = ack.finish_event
                    if key in self.seen_acks[direction]:
                        continue
                    elapsed = ack.start_event.elapsed_time(ack.finish_event) / 1000
                    if elapsed > 0:
                        samples.append((ack.num_tokens, elapsed))
            self.seen_acks[direction] = seen

    def bandwidth(self, direction):
        """读写分开估速，返回每秒能搬多少个 token 的 KV。"""
        samples = self.transfer_samples[direction]
        if samples:
            return sum(n for n, _ in samples) / sum(t for _, t in samples)
        # 没有实测值时，先用 8 GiB/s 除以本模型每个 token 的 KV 字节数。
        return (
            8 * 1024**3 / self.tree_cache.cache_controller.mem_pool_host.size_per_token
        )

    def transfer_seconds(self, direction, tokens):
        # 既要等还在排队的工作，也要等已提交、尚未回收 ACK 的工作，再加本次 token 数。
        cc = self.tree_cache.cache_controller
        pending = sum(
            len(op.device_indices) for op in getattr(cc, f"{direction}_queue")
        )
        pending += sum(a.num_tokens for a in getattr(cc, f"ack_{direction}_queue"))
        return (pending + tokens) / self.bandwidth(direction)

    def resume_cost(self, req, ready=0.0, io_ready=None):
        # prefix_len 是 GPU 命中的前缀。原生匹配会留最后一个 token 给下一次前向。
        # 例如总长 225、GPU 命中 96，还有 225 - 96 - 1 = 128 个历史位置待恢复。
        missing = max(
            len(req.origin_input_ids) + len(req.output_ids) - req.prefix_len - 1, 0
        )
        host = min(req.host_hit_length, missing)
        recompute = ready + self.prefill_seconds(missing)
        if not host:
            return "recompute", recompute
        # 两条路都按「从现在起何时恢复完」比较。加载须等计算和 I/O 都就绪，
        # 读回 CPU 命中的部分后，剩余后缀仍要重算。
        if io_ready is None:
            io_ready = self.transfer_seconds("load", 0) + self.transfer_seconds(
                "write", 0
            )
        load = (
            max(ready, io_ready)
            + host / self.bandwidth("load")
            + self.prefill_seconds(missing - host)
        )
        if recompute < load:
            return "recompute", recompute
        return "load", load

    def prepare_resume(self, req):
        # 重算时只保留 GPU 命中，原生 prefill 补齐后缀，CPU 共享副本不受影响。
        if req.host_hit_length and self.resume_cost(req)[0] == "recompute":
            req.host_hit_length = 0
            req.host_loaded_length = 0
            req.best_match_node = req.last_node

    def safe_to_pause(self, req):
        # tail 是树尚未接管的 GPU 尾部。预算里给这段写回、等待一片、整段 KV 载回都留时间。
        # switch 单位为秒，乘阅读速度后得到要攒的 token 数，才可与状态表里的余额直接比较。
        tail = max(req.kv.kv_committed_len - req.kv.cache_protected_len, 0)
        switch = (
            self.interval
            + self.transfer_seconds("write", tail)
            + self.transfer_seconds("load", req.kv.kv_committed_len)
        )
        return (
            bool(req.output_ids)
            and self.states[req.rid].tokens
            >= self.conservativeness * self.speed(req) * switch
        )

    def footprint(self, req):
        # 常规调度只预留下个时间片的增长。过载回退时按剩余全部输出估算，优先把旧请求做完。
        remaining = max(req.sampling_params.max_new_tokens - len(req.output_ids), 0)
        growth = min(remaining, self.decode_reserve)
        if self.fcfs:
            growth = remaining
        tokens = len(req.origin_input_ids) + len(req.output_ids) + growth
        # token 数向上取整页，另留一页，与原生 PrefillAdder 的对齐开销一致。
        return math.ceil(tokens / self.page_size) * self.page_size + self.page_size

    def _expected_kv(self, req):
        """估计请求在稳态生命周期内的平均 KV 占用，防止冷启动短提示过度准入。"""
        prompt = len(req.origin_input_ids)
        out = len(req.output_ids)
        cur = prompt + out
        if self.completed_outputs:
            est_out = 0.5 * (sum(self.completed_outputs) / len(self.completed_outputs))
        else:
            est_out = 0.5 * min(req.sampling_params.max_new_tokens, 2048)
        est = prompt + est_out
        return cur if cur > est else est

    def utility(self, req, delay, size):
        """给本片执行这个请求打分。先扣恢复延迟，再估计能生成多少、能少等多久。"""
        state = self.states[req.rid]
        speed = self.speed(req)
        rate = 1 / self.decode_seconds(size)
        # 普通 decode 每条请求每步产生一个 token。rate 是其中一条流的生成速度，
        # delay 是从现在到它可以开始生成的等待时间，两者共同决定它在本片能生成多少。
        duration = max(self.interval - delay, 0.0)
        generated = min(
            rate * duration, req.sampling_params.max_new_tokens - len(req.output_ids)
        )
        # 最终输出长度未知，用请求的输出上限作近似。缓冲不足上限的 10% 时，
        # 每个新 token 计满分，10% 到 20% 之间逐渐降到零，让缓冲充足的流让出算力。
        tau = max(1.0, 0.1 * req.sampling_params.max_new_tokens)
        value = min(1.0, max(0.0, 2 - state.tokens / tau))
        off_buffer = max(state.tokens - speed * self.interval, 0.0)
        before_forward = max(state.tokens - speed * min(delay, self.interval), 0.0)
        on_buffer = max(0.0, before_forward + generated - speed * duration)
        # off_buffer 和 on_buffer 是本片跳过或执行时的期末余额。指数项之差
        # 表示执行后减少的空缓冲惩罚，gamma 决定这部分在总分中的权重。
        score = value * generated + self.gamma * (
            math.exp(-off_buffer) - math.exp(-on_buffer)
        )
        if state.produced:
            cover = state.tokens / speed
            # 已经开始的流如果再等一片，用户可能读完全部缓冲。把现在恢复预计省下的等待也计入得分。
            saved_stall = min(self.interval, max(0.0, delay + self.interval - cover))
            score += self.gamma * speed * saved_stall
            # 已经断流的请求按连续停顿时长叠加防饥饿老化加权，避免长上下文流被反复跳过。
            if state.stall_seconds > 0.0:
                score += self.gamma * speed * min(state.stall_seconds, 10.0)
        return score

    def choose(self, order, pinned, running_ids):
        # 先放入必须保留的请求，再按候选顺序试放，每次同时检查 KV 容量和请求槽数。
        selected = list(pinned)
        used = sum(self.footprint(r) for r in pinned)
        for req in order:
            cost = self.footprint(req)
            if used + cost <= self.memory_tokens and len(selected) < self.maximum:
                selected.append(req)
                used += cost
        # 本组选定后，落选的运行请求需要写回尾部。公共 I/O 排队时间只估一次，
        # 随后把前一条请求的恢复完成时间传给下一条，避免重复计算同一段等待。
        victim_write = sum(self.running_tails.values()) - sum(
            self.running_tails.get(r.rid, 0) for r in selected
        )
        io_ready = self.transfer_seconds("write", victim_write) + self.transfer_seconds(
            "load", 0
        )
        delay, total = 0.0, 0.0
        for req in selected:
            if req.rid not in running_ids:
                _, delay = self.resume_cost(req, delay, io_ready)
            total += self.utility(req, delay, len(selected))
        # Python 按顺序比较元组。先尽量接回紧急且断流更久的请求，再比较总效用。
        urgent_score = 0.0
        age_scale = 5.0 * self.interval
        for r in selected:
            if r.rid in self.urgent:
                stall = self.states[r.rid].stall_seconds
                urgent_score += 1.0 + (
                    min(stall, 15.0) / age_scale if stall > 0.0 else 0.0
                )
        return selected, (urgent_score, total)

    def _compile_plan_context(self, pinned, candidates, running_ids):
        """预计算一次规划内的不变量与候选特征，消除局部搜索中的重复扫描和浮点回归。"""
        n_mean, t_mean, slope = self._decode_linear_fit()
        max_sel = min(self.maximum, len(pinned) + len(candidates))
        rates = [0.0] + [
            1.0 / max(0.001, t_mean + slope * (s - n_mean))
            for s in range(1, max_sel + 1)
        ]
        inv_bw_write = 1.0 / self.bandwidth("write")
        inv_bw_load = 1.0 / self.bandwidth("load")
        cc = self.tree_cache.cache_controller
        base_write_tokens = sum(len(op.device_indices) for op in cc.write_queue) + sum(
            a.num_tokens for a in cc.ack_write_queue
        )
        base_load_sec = (
            sum(len(op.device_indices) for op in cc.load_queue)
            + sum(a.num_tokens for a in cc.ack_load_queue)
        ) * inv_bw_load
        prefill_per_tok = (
            sum(t for _, t in self.prefill_samples)
            / sum(n for n, _ in self.prefill_samples)
            if self.prefill_samples
            else 0.0002
        )
        total_tails = sum(self.running_tails.values())
        interval = self.interval
        exp = math.exp

        def pack(req):
            rid = req.rid
            state = self.states[rid]
            speed = self.speed(req)
            out_len = len(req.output_ids)
            max_new = req.sampling_params.max_new_tokens
            remaining = max_new - out_len
            if remaining < 0:
                remaining = 0
            missing = len(req.origin_input_ids) + out_len - req.prefix_len - 1
            if missing < 0:
                missing = 0
            host = req.host_hit_length if req.host_hit_length < missing else missing
            recompute_dur = missing * prefill_per_tok
            load_dur = (
                host * inv_bw_load + (missing - host) * prefill_per_tok
                if host
                else 0.0
            )
            tau = 0.1 * max_new
            if tau < 1.0:
                tau = 1.0
            val = 2.0 - state.tokens / tau
            if val > 1.0:
                val = 1.0
            elif val < 0.0:
                val = 0.0
            off_buf = state.tokens - speed * interval
            if off_buf < 0.0:
                off_buf = 0.0
            exp_off = exp(-off_buf)
            cover = state.tokens / speed
            stall = state.stall_seconds
            stall_bonus = (
                self.gamma * speed * (10.0 if stall > 10.0 else stall)
                if state.produced and stall > 0.0
                else 0.0
            )
            urgent_weight = (
                1.0 + ((15.0 if stall > 15.0 else stall) / (5.0 * interval) if stall > 0.0 else 0.0)
                if rid in self.urgent
                else 0.0
            )
            return (
                req,
                self.footprint(req),
                host,
                recompute_dur,
                load_dur,
                speed,
                state.tokens,
                state.produced,
                remaining,
                val,
                exp_off,
                cover,
                self.running_tails.get(rid, 0),
                rid in running_ids,
                urgent_weight,
                stall_bonus,
            )

        pinned_infos = [pack(r) for r in pinned]
        cand_infos = [pack(r) for r in candidates]
        pinned_used = sum(info[1] for info in pinned_infos)
        return (
            pinned_infos,
            cand_infos,
            pinned_used,
            rates,
            inv_bw_write,
            base_write_tokens,
            base_load_sec,
            total_tails,
        )

    def _choose_fast(
        self,
        cand_infos,
        pinned_infos,
        pinned_used,
        rates,
        inv_bw_write,
        base_write_tokens,
        base_load_sec,
        total_tails,
    ):
        """使用预计算特征完成单次选集与效用打分，数学上与 choose 完全等价。"""
        mem_limit = self.memory_tokens
        max_reqs = self.maximum
        interval = self.interval
        gamma = self.gamma
        exp = math.exp

        selected = list(pinned_infos)
        used = pinned_used
        n_sel = len(selected)
        sel_flags = [False] * len(cand_infos)
        kept_tails = 0
        for info in pinned_infos:
            kept_tails += info[12]
        for idx, info in enumerate(cand_infos):
            cost = info[1]
            if used + cost <= mem_limit and n_sel < max_reqs:
                selected.append(info)
                sel_flags[idx] = True
                used += cost
                n_sel += 1
                kept_tails += info[12]

        victim_write = total_tails - kept_tails
        io_ready = (base_write_tokens + victim_write) * inv_bw_write + base_load_sec
        rate = rates[n_sel] if n_sel else 0.0
        delay = 0.0
        total = 0.0
        urgent_score = 0.0
        for info in selected:
            if not info[13]:
                rec = delay + info[3]
                if info[2]:
                    start_io = delay if delay > io_ready else io_ready
                    ld = start_io + info[4]
                    delay = rec if rec < ld else ld
                else:
                    delay = rec
            urgent_score += info[14]
            speed = info[5]
            tokens = info[6]
            duration = interval - delay
            if duration < 0.0:
                duration = 0.0
            gen = rate * duration
            rem = info[8]
            if gen > rem:
                gen = rem
            d_min = delay if delay < interval else interval
            before_fwd = tokens - speed * d_min
            if before_fwd < 0.0:
                before_fwd = 0.0
            on_buf = before_fwd + gen - speed * duration
            if on_buf < 0.0:
                on_buf = 0.0
            score = info[9] * gen + gamma * (info[10] - exp(-on_buf))
            if info[7]:
                saved = delay + interval - info[11]
                if saved > 0.0:
                    if saved > interval:
                        saved = interval
                    score += gamma * speed * saved
                score += info[15]
            total += score
        return selected, sel_flags, (urgent_score, total)

    def slice_limits(self, selected):
        """把单片新增量换成累计输出上限。原生准入器会减去请求已经生成的数量。"""
        return {
            r.rid: min(
                r.sampling_params.max_new_tokens,
                len(r.output_ids) + self.decode_reserve,
            )
            for r in selected
        }

    def needs_sync(self, running, waiting, chunked_req=None, *, now=None) -> bool:
        """Overlap 模式下判断是否需先排空上一批结果，确保重规划与撤回无竞态。"""
        if chunked_req is not None:
            return False
        if not running and not waiting:
            return True
        if not self.allowed:
            return True
        now = time.monotonic() if now is None else now
        # 预留 5ms 余量，避免 should_process_last_batch_early 与 update 之间跨过时间片边界。
        if now - self.last_schedule >= self.interval - 0.005:
            return True
        if self.output_limits is not None and any(
            len(r.output_ids) + 1 >= self.output_limits.get(r.rid, math.inf)
            for r in running
        ):
            return True
        return False

    def update(
        self, running, waiting, chunked_req=None, *, now=None, allow_replan=True
    ):
        """每轮更新消费量，需要换片时做两阶段选择，返回本轮要从运行批撤下的请求。"""
        now = time.monotonic() if now is None else now
        elapsed = now - self.last_update
        self.last_update = now
        all_reqs = list(running) + list(waiting) + ([chunked_req] if chunked_req else [])
        live = []
        for r in all_reqs:
            if r.finished():
                if r.rid in self.states and r.output_ids:
                    out_len = len(r.output_ids)
                    self.completed_lengths.append(len(r.origin_input_ids) + out_len)
                    self.completed_outputs.append(out_len)
            else:
                live.append(r)
        # 恢复旧请求的余额，只给首次见到的请求发到达序号。构造新表时自然移除已完成请求。
        previous = self.states
        self.states = {}
        for req in live:
            if req.rid not in previous:
                previous[req.rid] = BufferState(arrival=self.arrivals)
                self.arrivals += 1
            state = previous[req.rid]
            state.update(len(req.output_ids), self.speed(req), elapsed)
            self.states[req.rid] = state
        self.members.intersection_update(self.states)
        self.allowed.intersection_update(self.states)
        # 写回队列排序要看当前余额。已经离开等待队列的请求也结束“正在撤下”的优先顺序。
        self.tree_cache.cache_controller.tokenflow_states = self.states
        self.tree_cache.cache_controller.tokenflow_retiring.intersection_update(
            r.rid for r in waiting
        )
        if not live:
            if previous:
                # 空闲间隔会扭曲批耗时，下一波请求重新收集计算样本。
                self.decode_samples.clear()
                self.prefill_samples.clear()
                self.service_samples.clear()
                self.last_result = None
            self.last_schedule = -math.inf
            self.output_limits = {}
            return []
        # 分块 prefill 跨多轮占用同一请求槽，先让原生逻辑接续。
        # Overlap 模式下若上一批尚未处理完（allow_replan=False），本步只更新缓冲账本，推迟 1 步再重规划。
        if chunked_req is not None or not allow_replan:
            return []
        exhausted = self.output_limits is not None and any(
            len(r.output_ids) >= self.output_limits.get(r.rid, math.inf)
            for r in running
        )
        # 这里提前返回的是本轮要撤下的请求列表。虚拟缓冲已经更新，上一轮的
        # allowed 和 output_limits 仍供后面的 Scheduler 使用，已有请求可以接着 decode。
        if now - self.last_schedule < self.interval and self.allowed and not exhausted:
            return []
        # 采用近期最快的 decode 步长估算可能增长的最大 token 数，避免预留太少。
        seconds = (
            min(t for _, t in self.decode_samples) if self.decode_samples else 0.02
        )
        self.decode_reserve = math.ceil(self.interval / seconds)
        # 粗筛只看余额能否撑过一片。进入完整规划后，safe_to_pause 才把读写排队时间也算进去。
        critical = any(
            self.states[r.rid].tokens / self.speed(r)
            <= self.interval * self.conservativeness
            for r in running
        )
        if not waiting and not critical:
            # 没人排队、现有请求的缓冲也够用，只给运行中的请求续一片显存预算。
            self.fcfs = False
            self.members = {r.rid for r in running}
            self.allowed = self.members.copy()
            self.output_limits = self.slice_limits(running)
            self.last_schedule = now
            return []
        self.last_schedule = now
        # 第一阶段选工作集。重新匹配等待请求的前缀，因为别的请求可能已经写回或腾出了 KV。
        for req in waiting:
            req.init_next_round_input(self.tree_cache)
        running_ids = {r.rid for r in running}
        self.members.update(running_ids)
        # 避免大量尚未开始的短输入请求拉低上下文均值，并结合已完成请求长度的稳态均值（0.5×最终长度）防止过度准入。
        mean_live = (
            sum(len(r.origin_input_ids) + len(r.output_ids) for r in live) / len(live)
        )
        mean_tokens = mean_live
        active = [r for r in live if r.rid in self.members or r.output_ids]
        if active:
            mean_active = (
                sum(len(r.origin_input_ids) + len(r.output_ids) for r in active)
                / len(active)
            )
            if mean_active > mean_tokens:
                mean_tokens = mean_active
        if self.completed_lengths:
            steady_mean = (
                0.5 * sum(self.completed_lengths) / len(self.completed_lengths)
            )
            if steady_mean > mean_tokens:
                mean_tokens = steady_mean
        static, limit = working_set_size(
            self.memory_tokens, mean_tokens, len(running), self.relaxation, self.maximum
        )
        # 缩小时先保住暂停就会断流的运行请求，再照顾已开始且扣除恢复开销后余量最小的流。
        if len(self.members) > limit:
            old = [r for r in live if r.rid in self.members]
            fixed = {r.rid for r in running if not self.safe_to_pause(r)}
            old.sort(
                key=lambda r: (
                    r.rid not in fixed,
                    not bool(r.output_ids),
                    self.states[r.rid].tokens / self.speed(r)
                    - (0 if r.rid in running_ids else self.resume_cost(r)[1]),
                    self.states[r.rid].arrival,
                )
            )
            self.members = {r.rid for r in old[: max(limit, len(fixed))]}
        # 理论供给 = 批大小 / 每步秒数。用实际花在 decode 的时间比例折算成全服务吞吐。
        capacity = (
            static / self.decode_seconds(static) if self.decode_samples else math.inf
        )
        if self.service_samples and self.decode_samples:
            decoding, service = map(sum, zip(*self.service_samples))
            if decoding > 0:
                capacity *= decoding / service
        demand = sum(self.speed(r) for r in live if r.rid in self.members)
        fallback = demand > capacity
        safe = all(self.safe_to_pause(r) for r in running)
        # 流式 SLA 准入控制：统计全量已开始且未结束的流（含工作集外暂停流），堵死“准入泄漏”与冷启动过载。
        live_by_rid = {r.rid: r for r in live}
        started_outside = {
            r.rid for r in waiting if r.output_ids and r.rid not in self.members
        }
        all_started = [
            r for r in live if r.rid in self.members or r.output_ids
        ]
        started_demand = sum(self.speed(r) for r in all_started)
        started_expected_kv = sum(self._expected_kv(r) for r in all_started)
        any_stalling = any(
            self.states[r.rid].stall_seconds > 0.0
            for r in all_started
            if r.output_ids
        )
        new_admit_expected_kv_cap = 1.15 * self.memory_tokens
        # 扩张时优先续上已开始且断流更久/余额更低的流，再按到达顺序接新人。
        for req in sorted(
            waiting,
            key=lambda r: (
                not bool(r.output_ids),
                -self.states[r.rid].stall_seconds if r.output_ids else 0.0,
                self.states[r.rid].tokens / self.speed(r) if r.output_ids else 0.0,
                self.states[r.rid].arrival,
            ),
        ):
            if req.rid in self.members:
                continue
            if fallback or len(self.members) >= limit:
                break
            is_new = not req.output_ids
            req_speed = self.speed(req)
            if is_new:
                # 若仍有已开始流滞留在工作集外，或已有流正在卡顿，禁止放行全新未开始流。
                if started_outside or any_stalling:
                    break
                req_expected_kv = self._expected_kv(req)
                if (
                    (running or len(self.members) >= 3)
                    and started_expected_kv + req_expected_kv > new_admit_expected_kv_cap
                ):
                    # 按稳态生命周期 KV 估算限制总在途流数，避免冷启动短提示瞬间过载。
                    break
                # 接纳全新流时基于全量已开始需求并预留 10% 供给余量给 prefill/换入开销。
                if self.members and started_demand + req_speed > 0.90 * capacity:
                    break
            if demand + req_speed > capacity:
                # 已有成员时只停止扩张。若成员自己的总需求已超供给，上面的 fallback 已置位。
                if self.members:
                    break
                # 连一条请求的目标速度都满足不了时，让它先尽力运行，以免队列永远空转。
                fallback = True
            if not safe:
                break
            self.members.add(req.rid)
            demand += req_speed
            if is_new:
                started_demand += req_speed
                started_expected_kv += req_expected_kv
            else:
                started_outside.discard(req.rid)
            if fallback:
                break
        # 滞回防饥饿置换：仅当被移出工作集的已开始流真实断流超过 2 个时间片时，每片至多置换 1 条，
        # 且要求让位成员未开始或拥有 >= 3 片安全缓冲，避免高频轮转引发车队效应和撤回抖动。
        if not fallback:
            stall_trigger = 2.0 * self.interval
            starving_orphans = [
                r
                for r in waiting
                if r.output_ids
                and r.rid not in self.members
                and self.states[r.rid].stall_seconds >= stall_trigger
            ]
            if starving_orphans:
                orphan = max(
                    starving_orphans,
                    key=lambda r: (
                        self.states[r.rid].stall_seconds,
                        -self.states[r.rid].arrival,
                    ),
                )
                orphan_speed = self.speed(orphan)
                min_donor_cover = self.conservativeness * self.interval * 3.0
                best_donor = None
                best_key = None
                for mid in self.members:
                    donor = live_by_rid.get(mid)
                    if donor is None:
                        continue
                    donor_speed = self.speed(donor)
                    if demand - donor_speed + orphan_speed > capacity:
                        continue
                    if not donor.output_ids and mid not in running_ids:
                        key = (0, -self.states[mid].arrival)
                    else:
                        if not donor.output_ids:
                            continue
                        if mid in running_ids and not self.safe_to_pause(donor):
                            continue
                        if self.states[mid].stall_seconds > 0.0:
                            continue
                        donor_cover = self.states[mid].tokens / donor_speed
                        donor_need = self.interval + (
                            0.0 if mid in running_ids else self.resume_cost(donor)[1]
                        )
                        if donor_cover <= donor_need or donor_cover < min_donor_cover:
                            continue
                        key = (1, -donor_cover)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_donor = donor
                if best_donor is not None:
                    self.members.remove(best_donor.rid)
                    self.members.add(orphan.rid)
                    demand += orphan_speed - self.speed(best_donor)
        self.fcfs = fallback
        # 第二阶段从工作集选本片 GPU 批。常规模式固定无法安全暂停的流，
        # 过载时固定还没给首 token 的运行请求，其余候选按到达顺序尽力服务。
        pinned = [
            r
            for r in running
            if (not r.output_ids if fallback else not self.safe_to_pause(r))
        ]
        pinned_ids = {r.rid for r in pinned}
        candidates = [
            r for r in live if r.rid in self.members and r.rid not in pinned_ids
        ]
        self.running_tails = {
            r.rid: max(0, r.kv.kv_committed_len - r.kv.cache_protected_len)
            for r in running
        }
        # 暂停流若撑不到“再等一片 + 恢复”的时刻，就进入优先恢复集合。
        self.urgent = (
            {
                r.rid
                for r in candidates
                if r.rid not in running_ids
                and r.output_ids
                and self.states[r.rid].tokens / self.speed(r)
                <= self.interval + self.resume_cost(r)[1]
            }
            if not fallback
            else set()
        )
        if fallback:
            candidates.sort(key=lambda r: self.states[r.rid].arrival)
        else:
            # 优先接回即将断流且已停顿更久者，同组按效用从高到低排列，分数相同则先到先得。
            candidates.sort(
                key=lambda r: (
                    r.rid not in self.urgent,
                    -self.states[r.rid].stall_seconds if r.rid in self.urgent else 0.0,
                    -self.utility(
                        r,
                        0 if r.rid in running_ids else self.resume_cost(r)[1],
                        len(self.members),
                    ),
                    self.states[r.rid].arrival,
                )
            )
        selected, objective = self.choose(candidates, pinned, running_ids)
        if fallback and not selected and candidates:
            # 完整输出预算可能比整个 KV 池都大，先把最早请求交给原生分块准入尝试推进。
            selected = candidates[:1]
        if not fallback and len(candidates) > 1:
            # 预计算本次规划的公共不变量，用零拷贝原地交换 + 无效交换剪枝加速局部搜索。
            (
                pinned_infos,
                cand_infos,
                pinned_used,
                rates,
                inv_bw_write,
                base_write_tokens,
                base_load_sec,
                total_tails,
            ) = self._compile_plan_context(pinned, candidates, running_ids)
            sel_infos, sel_flags, objective = self._choose_fast(
                cand_infos,
                pinned_infos,
                pinned_used,
                rates,
                inv_bw_write,
                base_write_tokens,
                base_load_sec,
                total_tails,
            )
            n_cand = len(cand_infos)
            for _ in range(5):
                improved = False
                for i in range(n_cand - 1):
                    # 剪枝 1：相邻两项都未入选，交换后贪心装入结果必完全相同。
                    # 剪枝 2：相邻两项都已入选且均在运行（零恢复延迟），交换不影响延迟与总效用。
                    sel_i = sel_flags[i]
                    sel_j = sel_flags[i + 1]
                    if not sel_i and not sel_j:
                        continue
                    if sel_i and sel_j and cand_infos[i][13] and cand_infos[i + 1][13]:
                        continue
                    cand_infos[i], cand_infos[i + 1] = cand_infos[i + 1], cand_infos[i]
                    trial_infos, trial_flags, value = self._choose_fast(
                        cand_infos,
                        pinned_infos,
                        pinned_used,
                        rates,
                        inv_bw_write,
                        base_write_tokens,
                        base_load_sec,
                        total_tails,
                    )
                    if value > objective:
                        sel_infos, sel_flags, objective = (
                            trial_infos,
                            trial_flags,
                            value,
                        )
                        improved = True
                        break
                    cand_infos[i], cand_infos[i + 1] = cand_infos[i + 1], cand_infos[i]
                if not improved:
                    break
            selected = [info[0] for info in sel_infos]
        self.allowed = {r.rid for r in selected}
        self.output_limits = None if fallback else self.slice_limits(selected)
        # 用原生优先级传递选定的次序，交给 Scheduler 真正撤下落选请求并释放其槽位。
        for i, req in enumerate(selected):
            req.priority = len(selected) - i
        victims = [r for r in running if r.rid not in self.allowed]
        self.tree_cache.cache_controller.tokenflow_retiring.update(
            r.rid for r in victims
        )
        return victims

    def transfer_budget(self, direction, seconds):
        """带宽（token/秒）乘以计算窗口（秒），取 80% 并向下对齐到页，最少给一页。"""
        return max(
            self.page_size,
            int(0.8 * self.bandwidth(direction) * seconds)
            // self.page_size
            * self.page_size,
        )

    def begin_compute(self, batch):
        """模型即将执行时，让写回流利用本批计算窗口搬一部分已就绪的 KV。"""
        from sglang.srt.mem_cache.l2_transfer import make_timing_event_pair

        cc = self.tree_cache.cache_controller
        kind = "decode" if batch.forward_mode.is_decode() else "prefill"
        units = len(batch.reqs) if kind == "decode" else max(batch.extend_num_tokens, 1)
        samples = self.gpu_samples[kind]
        if not samples:
            seconds = (
                self.decode_seconds(units)
                if kind == "decode"
                else self.prefill_seconds(units)
            )
        elif kind == "prefill":
            seconds = units * sum(t for _, t in samples) / sum(n for n, _ in samples)
        else:
            nearest = min(abs(n - units) for n, _ in samples)
            matched = [t for n, t in samples if abs(n - units) == nearest]
            seconds = sum(matched) / len(matched)
        # 之前已提交、仍在拷贝的 token 会占用这个窗口。若总预算为 80、在途为 32，
        # 此次最多新发 48 个。若在途量已用完预算，start_writing 会让队列留待下一批。
        budget = self.transfer_budget("write", seconds)
        budget -= sum(
            a.num_tokens for a in cc.ack_write_queue if not a.finish_event.query()
        )
        cc.tokenflow_write_budget = budget
        start, end, timed = make_timing_event_pair()
        start.record()
        cc.start_writing()
        # 预算只在这次提交时开放。返回后 Scheduler 执行模型并记录 end，下一轮回收计时。
        cc.tokenflow_write_budget = 0
        if timed:
            self.windows.append((start, end, kind, units))
        self.compute_end = end

    def advance_load(self, waiting, running, chunked_req):
        """为本片优先级最高的暂停流预先载回一段。返回 True 时暂缓新 prefill，已有 decode 可继续。"""
        from sglang.srt.mem_cache.common import match_kv_cache

        cc = self.tree_cache.cache_controller
        if self.preload_event is not None:
            # 一次只推进一段。事件完成后重新匹配树，才能看到这次搬回的前缀并确定下一段。
            if not self.preload_event.query():
                return True
            self.preload_event = None
        if chunked_req is not None:
            return False
        resuming = [r for r in waiting if r.output_ids and r.rid in self.allowed]
        if not resuming:
            return False
        req = max(resuming, key=lambda r: r.priority)
        req.init_next_round_input(self.tree_cache)
        if not req.host_hit_length or self.resume_cost(req)[0] != "load":
            return False
        # 每次至多载入一个树段，也受本片带宽限制。只需腾出这一段的页，
        # 额外给每条运行流及待恢复流各留一页，使现有 decode 还能前进。
        available = self.tree_cache.token_to_kv_pool_allocator.available_size()
        segment = min(
            req.host_hit_length, cc.tokenflow_segment, cc.tokenflow_load_chunk
        )
        # 例如 1 条运行流、页长 16、本段 32，至少要有 32 + (1+1)×16 = 64 个可用或可回收槽位。
        headroom = (len(running) + 1) * self.page_size
        if available + self.tree_cache.full_evictable_size() < segment + headroom:
            return False
        # 只匹配到本段末尾，原生树会在边界拆分共享前缀。load_back 持锁保护搬运中的页。
        match = match_kv_cache(
            req,
            self.tree_cache,
            req.full_untruncated_fill_ids,
            max_prefix_len=req.prefix_len + segment,
        )
        if not match.host_hit_length or not self.tree_cache.has_free_load_back_slot():
            return False
        if not self.tree_cache.load_back(match.best_match_node, req=req):
            return False
        cc.start_loading()
        # 提交后保存完成事件。下一轮先查它，再从当时仍在等待的请求里选人。
        # 如果请求在两段之间离队，已提交的这段完成后就会转去服务其他请求。
        self.preload_event = cc.ack_load_queue[-1].finish_event
        return True

    def checkpoint(self, reqs, *, is_decode=False):
        """批结束时，把新产生且已提交的整页 KV 挂到前缀树，供后续计算窗口写回。"""
        seconds = self.decode_seconds(max(1, len(reqs)))
        cc = self.tree_cache.cache_controller
        cc.tokenflow_load_chunk = self.transfer_budget("load", seconds)
        # 仅对 decode 的未备份整页增量应用阈值，预填充和撤回不受影响。
        threshold = self.checkpoint_threshold if is_decode else self.page_size
        pending = []
        for req in reqs:
            if req.finished() or not req.kv.holds_kv or req.skip_radix_cache_insert:
                continue
            length = req.kv.kv_committed_len // self.page_size * self.page_size
            count = length - req.kv.cache_protected_len
            if count >= threshold:
                state = self.states.get(req.rid)
                pending.append((state.tokens if state else 0, req, count))

        # 先备份缓冲充足的请求，实际写入量仍受本批共享预算限制。
        if not pending:
            return
        budget = self.transfer_budget("write", seconds)
        pending.sort(key=lambda item: item[0], reverse=True)
        for _, req, count in pending:
            amount = min(count, budget)
            req.refresh_fill_ids()
            self.tree_cache.checkpoint(req, up_to=req.kv.cache_protected_len + amount)
            budget -= amount
            if budget < self.page_size:
                break

    def flush_idle(self):
        # 服务空闲时没有模型窗口触发写回，按单请求一步的预算继续排空队列。
        cc = self.tree_cache.cache_controller
        cc.tokenflow_write_budget = self.transfer_budget(
            "write", self.decode_seconds(1)
        )
        cc.start_writing()
        cc.tokenflow_write_budget = 0
