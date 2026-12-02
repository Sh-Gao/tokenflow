import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.managers.tokenflow import BufferState, TokenFlow, working_set_size
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def request(rid="r", output=0, prompt=128, speed=20):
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
    config = dict(
        tokenflow_interval=1.0,
        tokenflow_output_speed=20.0,
        tokenflow_buffer_conservativeness=1.0,
        tokenflow_working_set_lambda=0.5,
        tokenflow_buffer_penalty=1.0,
        tokenflow_ablation="none",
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
        self.assertEqual(policy(max_running_requests=None).maximum, 64)

    def test_transfer_event_overlap_uses_shared_cuda_timeline(self):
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
        self.assertAlmostEqual(p.counters["io_event_overlap_s"], 0.001)
        p.observe_transfers()
        self.assertAlmostEqual(p.counters["io_event_overlap_s"], 0.001)

    def test_prefill_profiler_uses_batch_token_count(self):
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
        s = BufferState()
        s.update(0, 20, 100)
        self.assertEqual((s.tokens, s.rebuffer_s), (0, 0))
        s.update(1, 20, 10)
        self.assertEqual((s.tokens, s.rebuffer_s), (1, 0))

    def test_real_elapsed_time_and_no_negative_debt(self):
        s = BufferState(tokens=10, produced=10)
        s.update(12, 20, 0.25)
        self.assertEqual(s.tokens, 7)
        s.update(12, 20, 0.75)
        self.assertEqual(s.tokens, 0)
        self.assertAlmostEqual(s.rebuffer_s, 0.4)
        s.update(13, 20, 0.2)
        self.assertAlmostEqual(s.rebuffer_s, 0.6)
        self.assertEqual(s.tokens, 1)

    def test_pause_resume_counts_only_new_tokens(self):
        p, r = policy(), request(output=100, speed=10)
        now = p.last_update
        p.update([r], [], now=now)
        p.update([], [r], now=now + 2)
        self.assertEqual(p.states[r.rid].tokens, 80)
        r.output_ids.append(3)
        p.update([r], [], now=now + 3)
        self.assertEqual(p.states[r.rid].tokens, 71)

    def test_equations_four_and_five(self):
        self.assertEqual(working_set_size(16000, 1000, 8, 0.5, 128), (16, 12))
        self.assertEqual(working_set_size(16000, 1000, 20, 0.5, 128), (16, 16))
        self.assertEqual(working_set_size(16000, 1000, 8, 1, 10), (10, 8))

    def test_cold_start_admits_zero_buffer_requests(self):
        p, r = policy(), request()
        p.update([], [r], now=p.last_update)
        self.assertIn(r.rid, p.allowed)
        self.assertIn(r.rid, p.members)

    def test_existing_unsafe_buffer_blocks_working_set_expansion(self):
        p, running, waiting = policy(), request("running", output=1), request("new")
        p.update([running], [waiting], now=p.last_update)
        self.assertNotIn(waiting.rid, p.members)
        self.assertEqual(p.counters["safe_admission_blocks"], 1)
        self.assertIn(running.rid, p.allowed)

    def test_capacity_constraint_blocks_overcommitment(self):
        p = policy(memory=256, tokenflow_working_set_lambda=0)
        p.decode_samples.append((1, 0.1))
        p.update([], [request("a"), request("b")], now=p.last_update)
        self.assertLessEqual(len(p.members), 1)
        self.assertGreater(p.counters["capacity_blocks"], 0)

    def test_single_unsatisfiable_consumer_still_runs_fcfs(self):
        p, r = policy(memory=256), request(speed=1000)
        p.decode_samples.append((1, 0.1))
        p.update([], [r], now=p.last_update)
        self.assertTrue(p.last_plan["fallback"])
        self.assertIn(r.rid, p.allowed)

    def test_overloaded_working_set_falls_back_without_unsafe_eviction(self):
        p, r = policy(memory=256), request(output=1, speed=100)
        p.decode_samples.append((1, 1.0))
        victims = p.update([r], [request("waiting")], now=p.last_update)
        self.assertTrue(p.last_plan["fallback"])
        self.assertEqual(victims, [])
        self.assertNotIn("waiting", p.members)

    def test_greedy_gpu_subset_actually_preempts_a_safe_member(self):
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
        p, r = policy(), request(output=100)
        p.states[r.rid] = BufferState(tokens=0, produced=100)
        urgent = p.utility(r, 0, 1)
        p.states[r.rid].tokens = 500
        self.assertGreater(urgent, p.utility(r, 0, 1))
        self.assertGreater(p.utility(r, 0, 1), p.utility(r, 0.5, 1))

    def test_load_vs_recompute_responds_to_io_queueing(self):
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
        self.assertEqual(p.counters["recompute_choices"], 1)

    def test_io_delay_and_safety_factor_prevent_preemption(self):
        p, r = policy(tokenflow_buffer_conservativeness=2), request(output=30)
        p.states[r.rid] = BufferState(tokens=30, produced=30)
        self.assertFalse(p.safe_to_pause(r))
        p.states[r.rid].tokens = 100
        self.assertTrue(p.safe_to_pause(r))
        p.tree_cache.cache_controller.load_queue.append(
            SimpleNamespace(device_indices=range(1_000_000))
        )
        self.assertFalse(p.safe_to_pause(r))

    def test_checkpoints_respect_dynamic_budget_and_committed_pages(self):
        p, r = policy(), request(output=1000)
        p.transfer_samples["write"].append((1000, 1.0))
        p.decode_samples.append((1, 0.1))
        self.assertEqual(p.write_budget(1), 80)
        p.checkpoint([r])
        p.tree_cache.checkpoint.assert_called_once_with(r, up_to=80)
        r.finished.return_value = True
        p.checkpoint([r])
        self.assertEqual(p.tree_cache.checkpoint.call_count, 1)

    def test_high_buffer_backups_go_first(self):
        p, a, b = policy(), request("a", output=100), request("b", output=100)
        p.states = {"a": BufferState(tokens=1), "b": BufferState(tokens=90)}
        p.checkpoint([a, b])
        self.assertIs(p.tree_cache.checkpoint.call_args_list[0].args[0], b)

    def test_chunked_prefill_is_not_preempted(self):
        p, r = policy(), request(output=100)
        self.assertEqual(p.update([], [], r, now=p.last_update + 2), [])
        self.assertIn(r.rid, p.states)
        self.assertEqual(p.counters["schedules"], 0)

    def test_finished_members_are_removed(self):
        p, r = policy(), request()
        p.update([], [r], now=p.last_update)
        r.finished.return_value = True
        p.update([], [r], now=p.last_update + 1)
        self.assertFalse(p.states or p.members or p.allowed)

    def test_interval_uses_seconds(self):
        p, r = policy(tokenflow_interval=0.5), request()
        now = p.last_update
        p.update([], [r], now=now)
        p.update([], [r], now=now + 0.49)
        self.assertEqual(p.counters["schedules"], 1)
        p.update([], [r], now=now + 0.5)
        self.assertEqual(p.counters["schedules"], 2)

    def test_exhausted_slice_replans_before_memory_headroom_runs_out(self):
        p, r = policy(), request(output=10)
        now = p.last_update
        p.update([r], [], now=now)
        end = p.output_limits[r.rid]
        r.output_ids.extend([3] * (end - len(r.output_ids)))
        p.update([r], [], now=now + 0.2)
        self.assertEqual(p.counters["schedules"], 1)
        self.assertEqual(p.counters["unpressured_slices"], 1)
        self.assertEqual(p.counters["slice_exhaustions"], 1)
        self.assertGreater(p.output_limits[r.rid], len(r.output_ids))

    def test_invalid_configuration(self):
        for changes in (
            {"tokenflow_interval": 0},
            {"tokenflow_output_speed": -1},
            {"tokenflow_working_set_lambda": 1.1},
            {"tokenflow_buffer_conservativeness": 0.5},
            {"tokenflow_buffer_penalty": float("nan")},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                policy(**changes)

    def test_unpressured_slice_preserves_running_and_advances_buffer_clock(self):
        p = policy()
        r = request(output=256)
        now = p.last_update
        p.update([r], [], now=now)
        p.update([r], [], now=now + 1)
        self.assertEqual(p.states[r.rid].tokens, 236)
        self.assertEqual(p.counters["schedules"], 0)
        self.assertEqual(p.allowed, {r.rid})
        p.update([r], [request("arrival")], now=now + 2)
        self.assertEqual(p.counters["schedules"], 1)

    def test_restore_longer_than_slice_prioritizes_drained_stream(self):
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
        p = policy(memory=512, tokenflow_working_set_lambda=0)
        p.decode_samples.append((4, 0.1))
        p.service_samples.extend([(0.1, 0.1), (0, 0.3)])
        p.update([], [request(speed=20)], now=p.last_update)
        self.assertAlmostEqual(p.last_plan["capacity"], 10)
        self.assertTrue(p.last_plan["fallback"])

    def test_shrinking_working_set_keeps_stream_that_cannot_be_paused(self):
        p = policy(memory=1024, tokenflow_working_set_lambda=0)
        low, high = (
            request("low", output=1, prompt=640),
            request("high", output=90, prompt=640),
        )
        p.members.update((low.rid, high.rid))
        victims = p.update(
            [low, high], [request("waiting", prompt=640)], now=p.last_update
        )
        self.assertEqual(p.last_plan["limit"], 1)
        self.assertEqual(p.members, {low.rid})
        self.assertEqual(victims, [high])

    def test_fcfs_releases_admission_after_overload_clears(self):
        p = policy(memory=1024, tokenflow_working_set_lambda=0)
        first, second, third = request("a", speed=300), request("b"), request("c")
        p.decode_samples.append((4, 1.0))
        now = p.last_update
        p.update([], [first, second], now=now)
        self.assertTrue(p.last_plan["fallback"])
        self.assertEqual(p.allowed, {"a"})
        first.finished.return_value = True
        p.decode_samples.clear()
        p.decode_samples.append((4, 0.02))
        # The retired request has left its owning queue before the next plan.
        p.update([], [second, third], now=now + 1)
        self.assertFalse(p.last_plan["fallback"])
        self.assertEqual(p.allowed, {"b", "c"})

    def test_first_token_prefill_and_replay_use_separate_batches(self):
        p = policy()
        fresh, replay = request("new"), request("replay", output=100)
        adder = SimpleNamespace(can_run_list=[], rem_chunk_tokens=2048)
        self.assertFalse(p.partition_prefill(fresh, adder, "recompute"))
        adder.can_run_list.append(fresh)
        self.assertTrue(p.partition_prefill(replay, adder, "recompute"))
        adder.can_run_list.clear()
        p.prefill_samples.append((128, 1))
        self.assertFalse(p.partition_prefill(replay, adder, "recompute"))
        self.assertEqual(adder.rem_chunk_tokens, 128)

    def test_buffer_drains_while_generation_is_slower_than_consumption(self):
        p, r = (
            policy(tokenflow_ablation="no-urgent-resume"),
            request(output=10, speed=10),
        )
        p.decode_samples.append((1, 0.2))
        p.states[r.rid] = BufferState(tokens=3, produced=10)
        self.assertAlmostEqual(p.utility(r, 0, 1), 5)

    def test_fully_restored_stream_can_join_first_token_batch(self):
        p = policy()
        fresh, restored = request("new"), request("restored", output=32)
        restored.prefix_len = (
            len(restored.origin_input_ids) + len(restored.output_ids) - 1
        )
        adder = SimpleNamespace(can_run_list=[], rem_chunk_tokens=2048)
        p.partition_prefill(fresh, adder, "recompute")
        adder.can_run_list.append(fresh)
        self.assertFalse(p.partition_prefill(restored, adder, "recompute"))

    def test_serial_recovery_also_gates_native_host_hit_admission(self):
        p, r = policy(tokenflow_ablation="no-load-evict-overlap"), request(output=1)
        r.host_hit_length = 100
        p.resume_cost = Mock(return_value=("load", 0.1))
        cc = p.tree_cache.cache_controller
        cc.tokenflow_retiring.add("victim")
        cc.write_queue.append(SimpleNamespace(tokenflow_owner="victim"))
        self.assertEqual(p.prepare_resume(r), "wait")
        cc.write_queue.clear()
        self.assertEqual(p.prepare_resume(r), "load")


class TestTokenFlowAblation(unittest.TestCase):
    def test_native_scheduler_defers_admission_without_preempting(self):
        p = policy(memory=256, tokenflow_ablation="native-scheduler")
        running = request("running", output=100)
        waiting = [request(str(i)) for i in range(8)]
        self.assertEqual(p.update([running], waiting, now=p.last_update), [])
        self.assertEqual(p.allowed, {r.rid for r in [running, *waiting]})
        self.assertIsNone(p.output_limits)

    def test_working_set_ablation_preserves_device_capacity(self):
        counts = []
        for variant in ("none", "no-working-set"):
            p = policy(memory=512, tokenflow_ablation=variant)
            waiting = [request(str(i)) for i in range(8)]
            p.update([], waiting, now=p.last_update)
            counts.append(len(p.members))
            self.assertLessEqual(
                sum(p.footprint(r) for r in waiting if r.rid in p.allowed), 512
            )
        self.assertGreater(counts[1], counts[0])

    def test_safety_ablation_still_protects_first_token(self):
        r = request(output=1)
        p = policy(tokenflow_ablation="no-safety")
        self.assertTrue(p.safe_to_pause(r))
        self.assertFalse(p.safe_to_pause(request(output=0)))
        full = policy()
        full.states[r.rid] = BufferState(tokens=0, produced=1)
        self.assertFalse(full.safe_to_pause(r))

    def test_capacity_ablation_admits_overloaded_consumers(self):
        counts = []
        for variant in ("none", "no-capacity"):
            p = policy(memory=4096, tokenflow_ablation=variant)
            p.decode_samples.append((1, 1.0))
            p.update(
                [], [request(str(i), speed=200) for i in range(3)], now=p.last_update
            )
            counts.append(len(p.members))
        self.assertEqual(counts, [1, 3])

    def test_buffer_utility_ablation_removes_buffer_preference(self):
        low, high = request("low", output=100), request("high", output=100)
        for variant in ("none", "no-buffer-utility"):
            p = policy(tokenflow_ablation=variant)
            p.states = {
                low.rid: BufferState(tokens=0, produced=100),
                high.rid: BufferState(tokens=300, produced=100),
            }
            scores = [p.utility(r, 0, 2) for r in (low, high)]
            if variant == "none":
                self.assertGreater(scores[0], scores[1])
            else:
                self.assertEqual(*scores)

    def test_io_score_ablation_ignores_delay_only_in_utility(self):
        r = request(output=100)
        p = policy(tokenflow_ablation="no-score-io")
        p.states[r.rid] = BufferState(tokens=40, produced=100)
        self.assertEqual(p.utility(r, 0, 1), p.utility(r, 0.9, 1))
        self.assertGreater(p.resume_cost(r)[1], 0)

    def test_local_search_ablation_keeps_single_greedy_pass(self):
        calls = []
        for variant in ("none", "no-local-search"):
            p = policy(memory=4096, tokenflow_ablation=variant)
            p.choose = Mock(wraps=p.choose)
            p.update([], [request(str(i)) for i in range(3)], now=p.last_update)
            calls.append(p.choose.call_count)
        self.assertGreater(calls[0], 1)
        self.assertEqual(calls[1], 1)

    def test_always_load_preserves_host_hit_despite_slow_io(self):
        for variant in ("none", "always-load"):
            p = policy(tokenflow_ablation=variant)
            r = request(prompt=256)
            r.host_hit_length = 128
            p.transfer_seconds = Mock(return_value=100)
            p.prepare_resume(r)
            self.assertEqual(r.host_hit_length, 128 if variant == "always-load" else 0)

    def test_no_proactive_write_keeps_pending_write_progress(self):
        p = policy(tokenflow_ablation="no-proactive-write")
        p.checkpoint([request(output=100)])
        p.tree_cache.checkpoint.assert_not_called()
        self.assertEqual(p.tree_cache.cache_controller.tokenflow_write_budget, 0)
        p.flush_idle()
        p.tree_cache.cache_controller.start_writing.assert_called_once()

    def test_write_reorder_ablation_changes_checkpoint_order(self):
        for variant in ("none", "no-write-reorder"):
            p = policy(tokenflow_ablation=variant)
            low, high = request("low", output=100), request("high", output=100)
            p.states = {
                low.rid: BufferState(tokens=10),
                high.rid: BufferState(tokens=100),
            }
            p.checkpoint([low, high])
            actual = [
                call.args[0].rid for call in p.tree_cache.checkpoint.call_args_list
            ]
            self.assertEqual(
                actual,
                ["low", "high"] if variant == "no-write-reorder" else ["high", "low"],
            )

    def test_transfer_budget_ablation_fits_whole_device_pool(self):
        p = policy(memory=4096, tokenflow_ablation="no-transfer-budget")
        p.bandwidth = Mock(return_value=1)
        self.assertEqual(p.write_budget(1), 4096)

    def test_slice_ablation_changes_both_planner_and_admission(self):
        r = request(output=100)
        p = policy(memory=4096, tokenflow_ablation="no-slice-budget")
        self.assertGreater(p.footprint(r), policy().footprint(r))
        p.update([], [r], now=p.last_update)
        self.assertIsNone(p.output_limits)


if __name__ == "__main__":
    unittest.main()
