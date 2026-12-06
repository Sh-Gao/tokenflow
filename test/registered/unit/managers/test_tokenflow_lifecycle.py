"""验证请求从 API 传到调度器、从运行批撤下，以及向原生准入器申请 KV 的边界。"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec

from sglang.api.v1.api_types import SamplingParams as ApiSamplingParams
from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.managers.scheduler_components import request_retirer
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestTokenFlowLifecycle(unittest.TestCase):
    def test_fixed_length_admission_uses_slice_without_truncating_output(self):
        # 时间片只改变还要留多少显存。用户要求的总输出长度在追加 token 后仍为 1000。
        adder = PrefillAdder.__new__(PrefillAdder)
        adder.new_token_ratio = 0.2
        adder.tokenflow_output_limits = {"r": 164}
        req = SimpleNamespace(
            rid="r",
            output_ids=[0] * 100,
            sampling_params=SimpleNamespace(ignore_eos=True, max_new_tokens=1000),
        )
        self.assertEqual(adder._get_running_request_total_token_offset(req), 64)
        self.assertEqual(adder._swa_new_tokens(req), 64)
        req.output_ids.extend([0] * 20)
        self.assertEqual(adder._swa_new_tokens(req), 44)
        self.assertEqual(req.sampling_params.max_new_tokens, 1000)
        adder.tokenflow_output_limits = None
        self.assertEqual(adder._get_running_request_total_token_offset(req), 880)

    def test_native_prefill_charge_matches_slice_capacity(self):
        # 原生组批用 512 个输入、64 个本片输出和 16 个对齐开销计算出 592 个槽。
        adder = PrefillAdder.__new__(PrefillAdder)
        adder.tokenflow_output_limits = {"r": 64}
        adder.per_req_token_overhead = 16
        adder._request_slot_reserve_for_req = Mock(return_value=0)
        adder._state_slots_for_req = Mock(return_value=0)
        req = SimpleNamespace(
            rid="r",
            output_ids=[],
            full_untruncated_fill_ids=[0] * 512,
            prefix_len=0,
            sampling_params=SimpleNamespace(max_new_tokens=2048),
        )
        self.assertEqual(adder._prefill_charge(req), (592, 0))
        adder.tokenflow_output_limits = None
        self.assertEqual(adder._prefill_charge(req), (2576, 0))

    def tearDown(self):
        reset_context()

    def test_retraction_checkpoints_without_global_write_wait(self):
        # 撤下请求时先交给前缀树，再尝试提交搬运，让其他请求在拷贝期间继续执行。
        publish(ServerArgs(model_path="dummy", enable_tokenflow=True), role="test")
        calls = []
        cache = Mock()
        cache.flush_pending_backups.side_effect = lambda: calls.append(("submit", {}))
        req = SimpleNamespace(
            rid="paused", kv=SimpleNamespace(holds_kv=True), resumable_by_reprefill=True
        )
        retirer = release_only_retirer(cache)
        with patch.object(
            request_retirer,
            "release_kv_cache",
            side_effect=lambda *a, **kw: calls.append(("release", kw)),
        ):
            self.assertTrue(retirer.retract(req, offload_kv=True))
        self.assertEqual(calls, [("release", {"checkpoint": True}), ("submit", {})])
        cache.writing_check.assert_not_called()

    def test_disabled_retraction_does_not_copy(self):
        # 关闭 TokenFlow 时，普通撤回沿用原生释放路径。
        publish(ServerArgs(model_path="dummy"), role="test")
        cache = Mock()
        req = SimpleNamespace(
            kv=SimpleNamespace(holds_kv=True), resumable_by_reprefill=True
        )
        with patch.object(request_retirer, "release_kv_cache") as release:
            self.assertTrue(release_only_retirer(cache).retract(req, offload_kv=True))
        release.assert_called_once_with(req, cache, checkpoint=False)
        cache.writing_check.assert_not_called()

    def test_interval_gate_does_not_touch_running_batch(self):
        # TokenFlow 已负责本轮抢占时，原生优先级逻辑不能再次撤下运行中的请求。
        adder = PrefillAdder.__new__(PrefillAdder)
        adder.tokenflow_preemption_ready = False
        # 传入空对象即可检验是否提前返回。若继续尝试原生抢占，就会访问对象缺少的请求字段。
        self.assertFalse(adder.preempt_to_schedule(object()))

    def test_output_speed_validation(self):
        # 逐个检查请求中的消费速度取值，遗漏该字段时允许使用服务默认值。
        for speed in (0, -1, float("inf"), float("nan"), "20", True, None):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                SamplingParams(custom_params={"output_speed": speed}).verify(128)
        SamplingParams(custom_params={"output_speed": 20}).verify(128)
        SamplingParams().verify(128)

    def test_output_speed_survives_http_schema_and_scheduler_ipc(self):
        # 检验阅读速度能经过 API 解析和进程间序列化，一直送到调度器。
        api = ApiSamplingParams.from_json_value(
            {"custom_params": {"output_speed": 15.0}}
        )
        params = SamplingParams(custom_params=api.custom_params)
        decoded = msgspec.msgpack.decode(
            msgspec.msgpack.encode(params), type=SamplingParams
        )
        self.assertEqual(decoded.custom_params["output_speed"], 15.0)


if __name__ == "__main__":
    unittest.main()
