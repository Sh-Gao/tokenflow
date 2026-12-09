"""用可控的时钟、请求长度和传输耗时验证调度决策，适合配合 TokenFlow.update 阅读。"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.managers.tokenflow import BufferState, TokenFlow, working_set_size
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def request(rid="r", output=0, prompt=128, speed=20):
    """构造策略所需的最小请求。output 代表已经发出的 token 数，speed 表示用户的消费速度。"""
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=[1] * prompt,
        output_ids=[2] * output,
        sampling_params=SimpleNamespace(
            custom_params={"output_speed": speed}, max_new_tokens=1024
        ),
        kv=SimpleNamespace(
            cache_protected_len=0, kv_committed_len=prompt + output - 1, holds_kv=True
        ),
        prefix_len=0,
        host_hit_length=0,
        host_loaded_length=0,
        last_node=0,
        best_match_node=2,
        skip_radix_cache_insert=False,
        priority=0,
        finished=Mock(return_value=False),
        refresh_fill_ids=Mock(),
        init_next_round_input=Mock(),
    )


def policy(memory=2048, **kwargs):
    """用空的读写队列和每页 16 个 token 构造策略，各用例可以单独设定显存或实测样本。"""
    config = dict(
        tokenflow_interval=1.0,
        tokenflow_output_speed=20.0,
        tokenflow_buffer_conservativeness=1.0,
        tokenflow_working_set_lambda=0.5,
        tokenflow_buffer_penalty=1.0,
        tokenflow_checkpoint_threshold=512,
        max_running_requests=128,
    )
    config.update(kwargs)
    cc = SimpleNamespace(
        write_queue=[],
        load_queue=[],
        ack_write_queue=[],
        ack_load_queue=[],
        mem_pool_host=SimpleNamespace(size_per_token=131072),
        start_writing=Mock(),
    )
    cache = SimpleNamespace(
        cache_controller=cc,
        checkpoint=Mock(),
        req_to_token_pool=SimpleNamespace(size=64),
    )
    return TokenFlow(SimpleNamespace(**config), cache, memory, 16)


class TestTokenFlow(unittest.TestCase):
    def test_automatic_request_limit_uses_allocated_pool(self):
        # 没有指定请求上限时，最多使用原生请求池已经分配的槽数。
        self.assertEqual(policy(max_running_requests=None).maximum, 64)

    def test_transfer_bandwidth_counts_each_completed_event_once(self):
        # 写回 32 个 token 耗时 2 毫秒，载入 64 个耗时 3 毫秒。同一 ACK 连续可见两次也只算一笔。
        def event(milliseconds):
            return SimpleNamespace(
                milliseconds=milliseconds,
                query=lambda: True,
                elapsed_time=lambda other: other.milliseconds - milliseconds,
            )

        p = policy()
        cc = p.tree_cache.cache_controller
        cc.ack_write_queue = [
            SimpleNamespace(
                timing_enabled=True,
                start_event=event(2),
                finish_event=event(4),
                num_tokens=32,
            )
        ]
        cc.ack_load_queue = [
            SimpleNamespace(
                timing_enabled=True,
                start_event=event(3),
                finish_event=event(6),
                num_tokens=64,
            )
        ]
        p.observe_transfers()
        p.observe_transfers()
        self.assertEqual(list(p.transfer_samples["write"]), [(32, 0.002)])
        self.assertEqual(list(p.transfer_samples["load"]), [(64, 0.003)])
        self.assertAlmostEqual(p.bandwidth("write"), 16_000)

    def test_prefill_profiler_uses_batch_token_count(self):
        # 单个请求可以一次预填充 512 个 token。估算每个 token 的耗时要用 512 作分母。
        p = policy()
        batch = SimpleNamespace(
            reqs=[request()],
            extend_num_tokens=512,
            forward_mode=SimpleNamespace(
                is_extend=lambda: True, is_decode=lambda: False
            ),
        )
        p.begin_forward(batch)
        p.forward_start -= 0.1
        p.end_forward(batch)
        self.assertEqual(p.prefill_samples[0][0], 512)
        self.assertGreaterEqual(p.prefill_samples[0][1], 0.1)

    def test_no_consumption_before_first_token(self):
        # 等待首 token 的时间不会扣掉将来才产生的内容，第一个 token 到达时余额为 1。
        s = BufferState()
        s.update(0, 20, 100)
        self.assertEqual(s.tokens, 0)
        s.update(1, 20, 10)
        self.assertEqual(s.tokens, 1)

    def test_real_elapsed_time_and_no_negative_debt(self):
        # 缓冲读空时余额归零，之后新生成的 token 可以立即被读到。
        s = BufferState(tokens=10, produced=10)
        s.update(12, 20, 0.25)
        self.assertEqual(s.tokens, 7)
        s.update(12, 20, 0.75)
        self.assertEqual(s.tokens, 0)
        s.update(13, 20, 0.2)
        self.assertEqual(s.tokens, 1)

    def test_pause_resume_counts_only_new_tokens(self):
        # 暂停两秒仍会消费缓冲，恢复时只加入新生成的一个 token。
        p, r = policy(), request(output=100, speed=10)
        now = p.last_update
        p.update([r], [], now=now)
        p.update([], [r], now=now + 2)
        self.assertEqual(p.states[r.rid].tokens, 80)
        r.output_ids.append(3)
        p.update([r], [], now=now + 3)
        self.assertEqual(p.states[r.rid].tokens, 71)

    def test_equations_four_and_five(self):
        # 分别核对显存估算的容量、按运行数放缓扩张的结果，以及请求槽数量的限制。
        self.assertEqual(working_set_size(16000, 1000, 8, 0.5, 128), (16, 12))
        self.assertEqual(working_set_size(16000, 1000, 20, 0.5, 128), (16, 16))
        self.assertEqual(working_set_size(16000, 1000, 8, 1, 10), (10, 8))

    def test_cold_start_admits_zero_buffer_requests(self):
        # 首个新请求还没有缓冲，空闲系统仍应把它选入工作集并开始生成。
        p, r = policy(), request()
        p.update([], [r], now=p.last_update)
        self.assertIn(r.rid, p.allowed)
        self.assertIn(r.rid, p.members)

    def test_existing_unsafe_buffer_blocks_working_set_expansion(self):
        # 运行请求只攒了一个 token，此时接纳新流可能导致断流，因此暂缓扩张。
        p, running, waiting = policy(), request("running", output=1), request("new")
        p.update([running], [waiting], now=p.last_update)
        self.assertNotIn(waiting.rid, p.members)
        self.assertIn(running.rid, p.allowed)

    def test_capacity_constraint_blocks_overcommitment(self):
        # 加入第二条流后总消费速度会超过实测供给，第一条流应保有工作集席位。
        p = policy(memory=256, tokenflow_working_set_lambda=0)
        p.decode_samples.append((1, 0.1))
        p.update([], [request("a"), request("b")], now=p.last_update)
        self.assertEqual(p.members, {"a"})

    def test_single_unsatisfiable_consumer_still_runs_fcfs(self):
        # 只有一个读得特别快的用户时，回退为先来先服务，让请求仍有进展。
        p, r = policy(memory=256), request(speed=1000)
        p.decode_samples.append((1, 0.1))
        p.update([], [r], now=p.last_update)
        self.assertTrue(p.fcfs)
        self.assertIn(r.rid, p.allowed)

    def test_overloaded_working_set_falls_back_without_unsafe_eviction(self):
        # 已有流的需求超过算力时，保留它并暂停接纳这条新请求。
        p, r = policy(memory=256), request(output=1, speed=100)
        p.decode_samples.append((1, 1.0))
        victims = p.update([r], [request("waiting")], now=p.last_update)
        self.assertTrue(p.fcfs)
        self.assertEqual(victims, [])
        self.assertNotIn("waiting", p.members)

    def test_greedy_gpu_subset_actually_preempts_a_safe_member(self):
        # 显存放不下两条流时，核对被暂停者的缓冲余量，以及被选者的 KV 总预算。
        p = policy(memory=512)
        p.decode_samples.append((2, 0.01))
        a, b = request("a", output=80), request("b", output=80)
        victims = p.update([a, b], [request("new")], now=p.last_update)
        self.assertEqual(len(victims), 1)
        self.assertTrue(p.safe_to_pause(victims[0]))
        selected = [r for r in (a, b) if r.rid in p.allowed]
        self.assertLessEqual(sum(p.footprint(r) for r in selected), p.memory_tokens)
        self.assertTrue(p.members.issubset({"a", "b", "new"}))

    def test_low_buffer_has_more_marginal_utility_than_excess_buffer(self):
        # 同一请求的余额越接近耗尽，本轮服务带来的价值越高。恢复等待会压缩可生成时间。
        p, r = policy(), request(output=100)
        p.states[r.rid] = BufferState(tokens=0, produced=100)
        urgent = p.utility(r, 0, 1)
        p.states[r.rid].tokens = 500
        self.assertGreater(urgent, p.utility(r, 0, 1))
        self.assertGreater(p.utility(r, 0, 1), p.utility(r, 0.5, 1))

    def test_local_search_fits_two_short_requests_instead_of_one_long(self):
        # 三条的可复用前缀都在 GPU，单独执行时效用相同。到达顺序让 336 槽的长请求排第一，
        # 相邻交换后，两条各需 144 槽的短请求都能放进 384 槽，总效用更高。
        p = policy(memory=384, tokenflow_working_set_lambda=0)
        waiting = [
            request("long", prompt=256),
            request("a", prompt=64),
            request("b", prompt=64),
        ]
        for req in waiting:
            req.prefix_len = len(req.origin_input_ids) - 1
        p.update([], waiting, now=p.last_update)
        self.assertEqual(p.members, {"long", "a", "b"})
        self.assertEqual(p.allowed, {"a", "b"})

    def test_load_vs_recompute_responds_to_io_queueing(self):
        # 空队列适合从 CPU 载回，积压很深时重算更快，准入前应相应清掉主存命中。
        p, r = policy(), request()
        r.host_hit_length = 112
        self.assertEqual(p.resume_cost(r)[0], "load")
        p.tree_cache.cache_controller.write_queue.append(
            SimpleNamespace(device_indices=range(1_000_000))
        )
        self.assertEqual(p.resume_cost(r)[0], "recompute")
        p.prepare_resume(r)
        self.assertEqual(r.host_hit_length, 0)
        self.assertEqual(r.best_match_node, r.last_node)

    def test_io_delay_and_safety_factor_prevent_preemption(self):
        # 同一个缓冲可能足以覆盖空队列的切换，也可能因载入积压而无法安全暂停。
        p, r = policy(tokenflow_buffer_conservativeness=2), request(output=30)
        p.states[r.rid] = BufferState(tokens=30, produced=30)
        self.assertFalse(p.safe_to_pause(r))
        p.states[r.rid].tokens = 100
        self.assertTrue(p.safe_to_pause(r))
        p.tree_cache.cache_controller.load_queue.append(
            SimpleNamespace(device_indices=range(1_000_000))
        )
        self.assertFalse(p.safe_to_pause(r))

    def test_staged_restore_only_needs_room_for_one_segment(self):
        # CPU 有 128 个 token，GPU 当前只有 16 个空槽，另有 32 个可回收槽。
        # 先载 32 个，留一页给后续生成。若请求随后取消，等这段完成便可停止。
        p, r = policy(), request(output=1)
        cache = p.tree_cache
        cc = cache.cache_controller
        cc.tokenflow_load_chunk = 32
        cache.token_to_kv_pool_allocator = SimpleNamespace(available_size=lambda: 16)
        cache.full_evictable_size = lambda: 32
        cache.has_free_load_back_slot = lambda: True
        cache.load_back = Mock(return_value=32)
        event = Mock()
        cc.start_loading = lambda: cc.ack_load_queue.append(
            SimpleNamespace(finish_event=event)
        )
        p.allowed = {r.rid}
        r.host_hit_length = 128
        r.full_untruncated_fill_ids = r.origin_input_ids + r.output_ids
        match = SimpleNamespace(host_hit_length=32, best_match_node=7)
        with patch(
            "sglang.srt.mem_cache.common.match_kv_cache", return_value=match
        ) as match_prefix:
            self.assertTrue(p.advance_load([r], [], None))
        match_prefix.assert_called_once_with(
            r, cache, r.full_untruncated_fill_ids, max_prefix_len=32
        )
        cache.load_back.assert_called_once_with(7, req=r)
        event.query.return_value = False
        self.assertTrue(p.advance_load([], [], None))
        event.query.return_value = True
        self.assertFalse(p.advance_load([], [], None))

    def test_checkpoints_respect_dynamic_budget_and_committed_pages(self):
        # 1000 token/秒乘以 0.1 秒，再取 80% 得 80 个 token。已结束的请求不再备份。
        p, r = policy(), request(output=1000)
        p.transfer_samples["write"].append((1000, 1.0))
        p.decode_samples.append((1, 0.1))
        p.checkpoint([r])
        p.tree_cache.checkpoint.assert_called_once_with(r, up_to=80)
        r.finished.return_value = True
        p.checkpoint([r])
        self.assertEqual(p.tree_cache.checkpoint.call_count, 1)

    def test_decode_checkpoint_uses_pending_pages_before_budget(self):
        p, r = policy(), request(output=512)
        r.kv.cache_protected_len = 128
        p.transfer_samples["write"].append((1000, 1.0))
        p.decode_samples.append((1, 0.1))
        # 已提交 639，扣除已保护的 128 后未满 512。达标后本批预算只够写 80。
        p.checkpoint([r], is_decode=True)
        p.tree_cache.checkpoint.assert_not_called()
        r.kv.kv_committed_len += 1
        p.checkpoint([r], is_decode=True)
        p.tree_cache.checkpoint.assert_called_once_with(r, up_to=208)

    def test_decode_threshold_rounds_to_pages_and_does_not_gate_prefill(self):
        p, r = policy(tokenflow_checkpoint_threshold=17), request(prompt=31, output=1)
        p.checkpoint([r], is_decode=True)
        p.tree_cache.checkpoint.assert_not_called()
        p.checkpoint([r], is_decode=False)
        p.tree_cache.checkpoint.assert_called_once_with(r, up_to=16)

    def test_high_buffer_backups_go_first(self):
        # 两条流都可以备份时，先交给前缀树的是缓冲更多、较可能被暂停的那条。
        p, a, b = policy(), request("a", output=100), request("b", output=100)
        p.states = {"a": BufferState(tokens=1), "b": BufferState(tokens=90)}
        p.checkpoint([a, b])
        self.assertIs(p.tree_cache.checkpoint.call_args_list[0].args[0], b)

    def test_chunked_prefill_is_not_preempted(self):
        # 分块执行中的请求继续更新缓冲账本，本轮让原生调度器完成分块续接。
        p, r = policy(), request(output=100)
        self.assertEqual(p.update([], [], r, now=p.last_update + 2), [])
        self.assertIn(r.rid, p.states)
        self.assertFalse(p.allowed)

    def test_finished_members_are_removed(self):
        # 请求结束后，从缓冲表、工作集和本片入选集合中清除同一个 ID。
        p, r = policy(), request()
        p.update([], [r], now=p.last_update)
        r.finished.return_value = True
        p.update([], [r], now=p.last_update + 1)
        self.assertFalse(p.states or p.members or p.allowed)

    def test_interval_uses_seconds(self):
        # 通过前缀匹配次数观察是否重新规划，间隔为 0.5 秒时，0.49 秒仍沿用原计划。
        p, r = policy(tokenflow_interval=0.5), request()
        now = p.last_update
        p.update([], [r], now=now)
        p.update([], [r], now=now + 0.49)
        self.assertEqual(r.init_next_round_input.call_count, 1)
        p.update([], [r], now=now + 0.5)
        self.assertEqual(r.init_next_round_input.call_count, 2)

    def test_exhausted_slice_replans_before_memory_headroom_runs_out(self):
        # 手动生成到本片上限，检验时间片虽未到期，预留额度也会续上。
        p, r = policy(), request(output=10)
        now = p.last_update
        p.update([r], [], now=now)
        end = p.output_limits[r.rid]
        r.output_ids.extend([3] * (end - len(r.output_ids)))
        p.update([r], [], now=now + 0.2)
        self.assertEqual(p.last_schedule, now + 0.2)
        self.assertGreater(p.output_limits[r.rid], len(r.output_ids))

    def test_invalid_configuration(self):
        # 在构造策略时拒绝不能用于计时、容量估计或缓冲评分的参数。
        for changes in (
            {"tokenflow_interval": 0},
            {"tokenflow_output_speed": -1},
            {"tokenflow_working_set_lambda": 1.1},
            {"tokenflow_buffer_conservativeness": 0.5},
            {"tokenflow_buffer_penalty": float("nan")},
            {"tokenflow_checkpoint_threshold": 0},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                policy(**changes)

    def test_unpressured_slice_preserves_running_and_advances_buffer_clock(self):
        # 轻载只更新缓冲并续预算，新请求到来才需要重新选人。
        p = policy()
        p.choose = Mock(wraps=p.choose)
        r = request(output=256)
        now = p.last_update
        p.update([r], [], now=now)
        p.update([r], [], now=now + 1)
        self.assertEqual(p.states[r.rid].tokens, 236)
        p.choose.assert_not_called()
        self.assertEqual(p.allowed, {r.rid})
        p.update([r], [request("arrival")], now=now + 2)
        p.choose.assert_called()

    def test_restore_longer_than_slice_prioritizes_drained_stream(self):
        # 一条暂停流的恢复时间已超过一片，缓冲又已见底，应尽早开始接回它。
        p = policy(memory=1160)
        resident = request("resident", output=500)
        paused = request("paused", output=1, prompt=800)
        p.states = {
            "resident": BufferState(tokens=500, produced=500),
            "paused": BufferState(tokens=0, produced=1),
        }
        p.members = set(p.states)
        p.prefill_samples.append((800, 1.2))
        self.assertGreater(p.utility(paused, 1.2, 2), p.utility(resident, 0, 2))
        p.update([resident], [paused], now=p.last_update)
        self.assertIn("paused", p.allowed)

    def test_shared_io_backlog_and_planned_victim_cost(self):
        # 两个候选共用已有 I/O 积压的等待时间，加一个待撤请求时只多算它的尾部写回。
        p = policy(memory=4096)
        a, b = [request(name, prompt=101) for name in ("a", "b")]
        for r in [a, b]:
            r.host_hit_length = 100
            p.states[r.rid] = BufferState()
        p.transfer_samples["load"].append((1000, 1))
        p.transfer_samples["write"].append((1000, 1))
        p.prefill_samples.append((100, 10))
        p.tree_cache.cache_controller.load_queue.append(
            SimpleNamespace(device_indices=range(1000))
        )
        p.utility = Mock(wraps=p.utility)
        p.choose([a, b], [], set())
        self.assertAlmostEqual(p.utility.call_args_list[-1].args[1], 1.2)
        p.running_tails = {"victim": 500}
        p.choose([a, b], [], {"victim"})
        self.assertAlmostEqual(p.utility.call_args_list[-1].args[1], 1.7)

    def test_capacity_charges_prefill_and_switching_time(self):
        # decode 速度为 40 token/秒，却只占服务时间的四分之一，消费速度超过 10 就要回退。
        for speed in (10, 11):
            p = policy(memory=512, tokenflow_working_set_lambda=0)
            p.decode_samples.append((4, 0.1))
            p.service_samples.extend([(0.1, 0.1), (0, 0.3)])
            p.update([], [request(speed=speed)], now=p.last_update)
            self.assertEqual(p.fcfs, speed > 10)

    def test_shrinking_working_set_keeps_stream_that_cannot_be_paused(self):
        # 长上下文使工作集收缩时，只有少量输出、无法安全暂停的流应优先留下。
        p = policy(memory=1024, tokenflow_working_set_lambda=0)
        low, high = (
            request("low", output=1, prompt=640),
            request("high", output=90, prompt=640),
        )
        p.members.update((low.rid, high.rid))
        victims = p.update(
            [low, high], [request("waiting", prompt=640)], now=p.last_update
        )
        self.assertEqual(p.members, {low.rid})
        self.assertEqual(victims, [high])

    def test_fcfs_releases_admission_after_overload_clears(self):
        # 高需求流离开且吞吐恢复后，重新接纳后续请求，退出先来先服务模式。
        p = policy(memory=1024, tokenflow_working_set_lambda=0)
        first, second, third = request("a", speed=300), request("b"), request("c")
        p.decode_samples.append((4, 1.0))
        now = p.last_update
        p.update([], [first, second], now=now)
        self.assertTrue(p.fcfs)
        self.assertEqual(p.allowed, {"a"})
        first.finished.return_value = True
        p.decode_samples.clear()
        p.decode_samples.append((4, 0.02))
        # 第一条请求已经离队。下一次估算的供给足以接纳后两条，可以退出过载回退。
        p.update([], [second, third], now=now + 1)
        self.assertFalse(p.fcfs)
        self.assertEqual(p.allowed, {"b", "c"})

    def test_buffer_drains_while_generation_is_slower_than_consumption(self):
        # 阅读快于生成时，分开核对新增内容与预计减少的卡顿各贡献多少分。
        p, r = policy(), request(output=10, speed=10)
        p.decode_samples.append((1, 0.2))
        p.states[r.rid] = BufferState(tokens=3, produced=10)
        # 这片可生成 5 个，缓冲只够读 0.3 秒。预计避免的 0.7 秒卡顿再贡献 7 分。
        self.assertAlmostEqual(p.utility(r, 0, 1), 12)


if __name__ == "__main__":
    unittest.main()
