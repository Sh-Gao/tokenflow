"""用槽位索引代替真实 KV 数据，检查切片边界、提交顺序和节点何时可以解锁。"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.managers.cache_controller import CacheOperation, HiCacheController


class TestPaperTransfers(unittest.TestCase):
    def controller(self, count=10):
        cc = HiCacheController.__new__(HiCacheController)
        cc.write_queue = [CacheOperation(torch.arange(count), torch.arange(count), 7)]
        cc.ack_write_queue = []
        cc.tokenflow_write_budget = 4
        cc.tokenflow_states = {}
        cc.tokenflow_retiring = set()
        cc.mem_pool_host = SimpleNamespace(size_per_token=128)
        cc.write_fence_stream = None
        cc.kv_storage = None
        cc._move_write_operation = lambda op: (op.host_indices, op.device_indices, None)
        cc._l2_transfers = Mock(return_value=[])
        cc.l2_transfer_engine = Mock()
        cc.l2_transfer_engine.submit_device_to_host.return_value = SimpleNamespace(
            start_event=Mock(), finish_event=Mock(), timing_enabled=True
        )
        return cc

    def test_partial_write_never_publishes_node_early(self):
        # 10 个索引先写 4 个时，ACK 不带节点号。最后 6 个也提交后，该节点才出现在 ACK 中。
        cc = self.controller()
        cc.start_writing()
        self.assertEqual(cc.ack_write_queue[0].node_ids, [])
        self.assertEqual(cc.ack_write_queue[0].num_tokens, 4)
        self.assertEqual(cc.write_queue[0].device_indices.tolist(), list(range(4, 10)))
        cc.start_writing()
        self.assertEqual(len(cc.ack_write_queue), 1)
        cc.tokenflow_write_budget = 6
        cc.start_writing()
        self.assertEqual(cc.ack_write_queue[-1].node_ids, [7])
        self.assertEqual(cc.write_queue, [])

    def test_forced_cleanup_drains_all_remaining_fragments(self):
        # 正常窗口用完额度后，阻塞清理仍可一次提交剩下 6 个 token。
        cc = self.controller()
        cc.start_writing()
        cc.start_writing(force=True)
        self.assertEqual([a.num_tokens for a in cc.ack_write_queue], [4, 6])
        self.assertEqual(cc.ack_write_queue[-1].node_ids, [7])

    def test_mixed_complete_and_partial_nodes_keep_separate_publication(self):
        # 预算能写完第一个节点并写第二个的一部分，完成通知只能列出第一个节点。
        cc = self.controller()
        cc.write_queue.append(CacheOperation(torch.arange(10), torch.arange(10), 8))
        cc.tokenflow_write_budget = 14
        cc.start_writing()
        self.assertEqual(cc.ack_write_queue[0].node_ids, [7])
        self.assertEqual(cc.write_queue[0].node_ids, [8])
        self.assertEqual(cc.write_queue[0].device_indices.tolist(), list(range(4, 10)))

    def test_disabled_controller_keeps_whole_write_behavior(self):
        # 没有 TokenFlow 预算时，原生控制器会一次提交全部 10 个索引。
        cc = self.controller()
        del cc.tokenflow_write_budget
        cc.start_writing()
        self.assertEqual(cc.ack_write_queue[0].node_ids, [7])
        self.assertEqual(cc.ack_write_queue[0].num_tokens, 10)

    def test_pending_queue_uses_live_owner_buffers_and_retires_leaf_first(self):
        # 撤下请求先写尾段。另一条流的余额后来变大时，下一次提交也应随之换顺序。
        cc = self.controller(count=4)
        cc.tokenflow_states = {
            "low": SimpleNamespace(tokens=2),
            "high": SimpleNamespace(tokens=80),
        }
        cc.tokenflow_retiring = {"high"}
        cc.write_queue[0].tokenflow_owner = "low"
        for node in (8, 9):
            op = CacheOperation(torch.arange(4), torch.arange(4), node)
            op.tokenflow_owner = "high"
            cc.write_queue.append(op)
        cc.start_writing()
        self.assertEqual(cc.ack_write_queue[-1].node_ids, [9])
        cc.tokenflow_states["low"].tokens = 100
        cc.tokenflow_write_budget = 4
        cc.start_writing()
        self.assertEqual(cc.ack_write_queue[-1].node_ids, [7])


if __name__ == "__main__":
    unittest.main()
