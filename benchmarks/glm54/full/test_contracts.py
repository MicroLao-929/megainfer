"""Host-only tests. Do not load vLLM or any NPU extension."""
import sys
from pathlib import Path
import struct
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'3rdparty/megakernel/python/blockrt/models/glm54'))
from contracts import StaticABI, layout, verify_commits, route_owners
from external import FrozenWeights, require_session


class GraphContract(unittest.TestCase):
    def test_boundaries(self):
        cfg=dict(loop_prelude_layers=26, loop_layers=28, loop_cycles=2, loop_coda_layers=24,
                 hidden_size=6144, num_attention_heads=64, first_k_dense_replace=3,
                 n_routed_experts=256, num_experts_per_tok=8, n_shared_experts=1, loop_swa_window=128,
                 index_topk=2048, indexer_types=['full' if i<3 or i%4==2 else 'shared' for i in range(78)])
        rows=layout(cfg)
        self.assertEqual([r.physical for r in rows], list(range(54))+list(range(26,78)))
        for i in range(54,82):
            self.assertEqual(rows[i].anchor,rows[i-28].anchor)
            self.assertEqual(rows[i].attention,'dual')
        self.assertEqual(sum(t.ffn=='moe' for t in rows),103)
        self.assertEqual(sum(t.attention=='full' for t in rows),21)

    def test_capacity(self):
        abi=StaticABI(136,64,256,2097152,32,768,8)
        row=dict(tiles=1,io_slots=32,tiling_bytes=5,max_out=768,max_self=8)
        self.assertEqual(abi.check([row]),464)
        for k,v in dict(tiles=65536,io_slots=33,max_out=769,max_self=9,tiling_bytes=2097152).items():
            with self.assertRaises(OverflowError):
                abi.check([{**row,k:v}])
        with self.assertRaises(ValueError):
            abi.check([{**row,'host_callback':True}])

    def test_all_to_one_and_empty(self):
        placements=[list(range(i*32,(i+1)*32)) for i in range(8)]
        for rank in [7,0,7]:
            result=route_owners([placements[rank][:8]]*8, placements)
            self.assertEqual([len(r) for r in result], [64*(r==rank) for r in range(8)])
        with self.assertRaises(ValueError):
            route_owners([[0]*8]*8,placements)

    def test_prefix_and_short_tail(self):
        self.assertEqual(verify_commits([(127,7,0,1),(128,7,7,2)],127,4),130)
        with self.assertRaises(ValueError):
            verify_commits([(127,7,0,1),(129,7,2,1)],127,3)

    def test_weight_guard(self):
        w=torch.randn(8,5)
        before=w.clone()
        guard=FrozenWeights({'a':w})
        with guard.guard():
            w.t()
            w.detach()
            for op in (lambda:w.t().contiguous(),lambda:w.clone(),lambda:w.to(torch.float64),
                       lambda:w.zero_(),lambda:w.add_(2),lambda:torch.empty_like(w).copy_(w)):
                with self.assertRaises(RuntimeError):
                    op()
        self.assertTrue(torch.equal(before,w))
        with self.assertRaises(RuntimeError):
            with guard.guard():
                w[2:3].clone()
        w.data=before
        with self.assertRaises(RuntimeError):
            guard.read('a')

    def test_packed_scale_views(self):
        w=torch.empty(128,dtype=torch.uint8)
        refs={'dq':w[:64],'kv':w[64:]}
        guard=FrozenWeights(refs)
        address=w.data_ptr()
        graph=SimpleNamespace(_static_scheduling=True,_stages=[],
            _nodes=[SimpleNamespace(inputs=list(refs.values()))],
            _session=SimpleNamespace(get_device_ptr_by_desc_index=lambda i:address),
            _tensor_objects=[w],_tensor_map={1:0},_written_desc_indices=set(),
            _captured_arg_slots={0:[(0,0),(8,64)]},
            _captured_arg_payload=struct.pack('<QQ',address,address+64))
        fake=ModuleType('blockrt.opnode')
        fake._resolve_tensor_id=lambda t:1
        with patch.dict(sys.modules,{'blockrt.opnode':fake}):
            self.assertEqual(guard.validate(graph,refs),{'names':2,'storages':1})
            graph._captured_arg_slots[0][1]=(8,32)
            graph._captured_arg_payload=struct.pack('<QQ',address,address+32)
            with self.assertRaises(RuntimeError):
                guard.validate(graph,refs)

    def test_device_addresses(self):
        w=torch.ones(8,4)[1:]
        address=w.data_ptr()
        guard=FrozenWeights({'w':w})
        op=SimpleNamespace(inputs=[w],is_eager_fallback=False)
        graph=SimpleNamespace(_static_scheduling=True,_stages=[],_nodes=[op],
            _session=SimpleNamespace(get_device_ptr_by_desc_index=lambda i:address),
            _tensor_map={id(w):1},_written_desc_indices=set(),
            _captured_arg_slots={1:[(0,0)]},_captured_arg_payload=struct.pack('<Q',address))
        require_session(graph,1)
        fake=ModuleType('blockrt.opnode')
        fake._resolve_tensor_id=id
        with patch.dict(sys.modules,{'blockrt.opnode':fake}):
            self.assertEqual(guard.validate(graph,{'w':w})['storages'],1)
            for tensor in (w.clone(), w[1:],w.t()):
                with self.assertRaises(RuntimeError):
                    guard.validate(graph,{'w':tensor})
            graph._captured_arg_payload=struct.pack('<Q',address+16)
            with self.assertRaises(RuntimeError):
                guard.validate(graph,{'w':w})
            graph._written_desc_indices.add(1)
            with self.assertRaises(RuntimeError):
                guard.validate(graph,{'w':w})
        op.is_eager_fallback=True
        with self.assertRaises(RuntimeError):
            require_session(graph,1)
