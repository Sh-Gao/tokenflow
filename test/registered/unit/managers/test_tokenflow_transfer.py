import unittest
from collections import Counter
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
        cc.tokenflow_transfer_counts = Counter()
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
        cc = self.controller()
        cc.start_writing()
        cc.start_writing(force=True)
        self.assertEqual([a.num_tokens for a in cc.ack_write_queue], [4, 6])
        self.assertEqual(cc.ack_write_queue[-1].node_ids, [7])

    def test_mixed_complete_and_partial_nodes_keep_separate_publication(self):
        cc = self.controller()
        cc.write_queue.append(CacheOperation(torch.arange(10), torch.arange(10), 8))
        cc.tokenflow_write_budget = 14
        cc.start_writing()
        self.assertEqual(cc.ack_write_queue[0].node_ids, [7])
        self.assertEqual(cc.write_queue[0].node_ids, [8])
        self.assertEqual(cc.tokenflow_transfer_counts["partial_write_submissions"], 1)

    def test_disabled_controller_keeps_whole_write_behavior(self):
        cc = self.controller()
        del cc.tokenflow_write_budget
        cc.start_writing()
        self.assertEqual(cc.ack_write_queue[0].node_ids, [7])
        self.assertEqual(cc.ack_write_queue[0].num_tokens, 10)

    def test_serial_io_waits_for_write_completion(self):
        for serial in (False, True):
            cc = self.controller()
            cc.tokenflow_serial_io = serial
            cc.start_writing()
            finish = cc.ack_write_queue[0].finish_event
            self.assertEqual(finish.synchronize.call_count, int(serial))

    def test_pending_queue_uses_live_owner_buffers_and_retires_leaf_first(self):
        cc = self.controller(count=4)
        cc.tokenflow_reorder = True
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
