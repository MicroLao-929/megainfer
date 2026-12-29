"""Join native Prefill launches to the live MK graph within the same rank."""
from pathlib import Path
from inventory import identify, dump
from addresses import decode


class WeightAudit:
    def __init__(self,worker,out):
        self.worker=worker
        self.path=Path(out)/f'weight-audit-{worker.rank}'
        self.path.mkdir()
        self.core=worker.model.language_model.model
        self.table=identify(self.core)
        self.observed=None
        self.steps=[]
        dump(self.path,'loaded.json',self.table)
        orig=worker.model.forward
        def prefill(*a,**kw):
            if self.observed is not None:
                return orig(*a,**kw)
            from megakernel._launch_capture import observe_launches
            from blockrt.ops.cann_capture import _function_name
            with observe_launches() as launches:
                result=orig(*a,**kw)
            report=decode(self.table,launches,_function_name)
            self.observed={(key,delta) for key,refs in report['uses'].items() for _,_,delta in refs}
            dump(self.path,'prefill.json',report)
            if identify(self.core)!=self.table:
                raise RuntimeError('loaded parameters changed during Prefill')
            return result
        worker.model.forward=prefill

    def record(self):
        from blockrt.models.glm54.target import memory
        from blockrt.opnode import _resolve_tensor_id
        session=self.worker.session
        if self.observed is None or session is None:
            raise RuntimeError('no native or graph evidence')
        session.readback()
        if identify(self.core)!=self.table:
            raise RuntimeError('native parameter changed during MK verification')
        graph=session.graph
        used=set()
        proof={}
        for name,t in session.weights.refs.items():
            root=t.untyped_storage().data_ptr()
            addr=t.data_ptr()
            used.add((root,addr-root))
            idx=graph._tensor_map[_resolve_tensor_id(t)]
            device=graph._session.get_device_ptr_by_desc_index(idx)
            # session.readback() checked the exact device bytes for these entries.
            pos=[p for p,delta in graph._captured_arg_slots.get(idx,()) if device+delta==addr]
            if addr!=device and not pos:
                raise RuntimeError('missing offset for '+name)
            proof[name]=[root,addr-root,idx,device,pos]
        missing=sorted(used-self.observed)
        unused=sorted(self.observed-used)
        roots={a for a,b in used}
        row=dict(rank=self.worker.rank,views=len(used),storages=len(roots),
                 bytes=sum(self.table[k]['bytes'] for k in roots if k in self.table),
                 native_views=len(self.observed),extra=missing,unused=unused,
                 replays=session.replays,memory=memory())
        if not self.steps:
            dump(self.path,'bindings.json',proof)
        self.steps.append(row)
        dump(self.path,'steps.json',self.steps)
        if missing or (self.worker.end==106 and unused):
            raise RuntimeError(f'prefill vs session: {len(missing)} extra, {len(unused)} missing')
        print('SHARED_WEIGHTS',self.worker.rank,len(roots),len(used),row['bytes'],flush=True)
