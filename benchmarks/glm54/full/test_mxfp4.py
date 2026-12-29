"""CPU-only tests for both observed W4A4 TensorList orderings."""
from copy import deepcopy
import math
import unittest
from audit_gmm import mxfp4 as fp


class Launches(unittest.TestCase):
    def w2(self, short):
        starts=[104,168,232,264,328,360,392,424,488] if short else [200,264,328,360,424,456,488,520,104]
        kernel=dict(name='GroupedMatmul_b4e490b2',kind=0,blocks=32,args=584,
                    placeholders=list(zip([0,8,16,24,32,40,48,72,88],starts)),
                    refs={'w2_weight':[224 if short else 320],'w2_weight_scale':[312 if short else 408]})
        weights={key:dict(storage=i,ptr=i,format=value.fmt,bytes=math.prod(value.shape),
                          view=[list(value.shape),list(value.stride),0,'torch.uint8',1])
                 for i,(key,value) in enumerate(fp.SPECS[fp.W2].items(),1)}
        return dict(group_list_type=0,weights=weights,kernels=[kernel])

    def test_valid(self):
        self.assertEqual(fp.validate(fp.W2,self.w2(False),self.w2(True))['target']['w2_weight'],224)
        self.assertEqual(fp.validate(fp.W2,self.w2(False),self.w2(False))['target']['w2_weight'],320)

    def test_out_of_bounds(self):
        for key,value in [('args',287),('kind',42),('blocks',0),('name','Add')]:
            bad=self.w2(True)
            bad['kernels'][0][key]=value
            with self.assertRaises(ValueError):
                fp.validate(fp.W2,self.w2(False),bad)

    def test_zero_copy(self):
        for key,value in [('storage',8),('ptr',9),('format',2),('bytes',1)]:
            bad=self.w2(True)
            bad['weights']['w2_weight'][key]=value
            with self.assertRaises(ValueError):
                fp.validate(fp.W2,deepcopy(bad),bad)
        bad=self.w2(True)
        bad['kernels'][0]['refs']['w2_weight']=[320]
        with self.assertRaises(ValueError):
            fp.validate(fp.W2,self.w2(False),bad)

    def test_metadata_not_payload(self):
        for pos in [0,8*18,8*50]:
            bad=self.w2(True)
            r=bad['kernels'][0]
            r['placeholders'][1]=(8,pos)
            with self.assertRaises(ValueError):
                fp.validate(fp.W2,self.w2(False),bad)
