"""Native ownership checks do not require a worker, weights, or a device."""
from types import SimpleNamespace as Obj
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'3rdparty/HybridInfer/hybridinfer/backends/vllm_ascend/glm54'))
from native_bindings import NativeTarget


def fixture():
    layout=Obj(start=26,first_loop_end=54,coda_start=82,physical_layers=78,
               physical_layer=lambda i: i if i<54 else i-28)
    core=Obj(loop_layout=layout,layers=[],embed_tokens=object(),norm=object(),damp_gates=[object(),object()])
    for slot in range(106):
        if 54<=slot<82:
            original=core.layers[slot-28]
            window=Obj(layer_name=str(slot),impl=Obj(source=original.self_attn.mla_attn.mla_attn,window=128))
            attrs=dict(vars(original),self_attn=Obj(mla_attn=window))
        else:
            attrs=dict(mlp=object(),input_layernorm=object(),post_attention_layernorm=object(),
                       self_attn=Obj(mla_attn=Obj(mla_attn=Obj(layer_name=str(slot)))))
        core.layers.append(Obj(**attrs))
    return Obj(language_model=Obj(model=core))


class NativeTests(unittest.TestCase):
    def test_layout(self):
        model=fixture()
        refs=NativeTarget(model)
        refs.validate(model)
        self.assertEqual([x['physical'] for x in refs.describe()],list(range(54))+list(range(26,78)))
        self.assertEqual(sum(x['window'] is not None for x in refs.describe()),28)
        refs.core.layers[55].mlp=object()
        with self.assertRaises(ValueError):
            refs.validate(model)

    def test_wrong_attention(self):
        model=fixture()
        model.language_model.model.layers[54].self_attn.mla_attn.impl.source=object()
        with self.assertRaises(ValueError):
            NativeTarget(model)
