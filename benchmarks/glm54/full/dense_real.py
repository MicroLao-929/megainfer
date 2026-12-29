"""Compare local projections, activation and reduced tensor to the live first FFN."""
import json
from pathlib import Path


def install(worker,out,arena):
    from blockrt.models.glm54.dense import DenseSession
    original=worker.verify_target
    old_close=worker.close
    mlp=worker.model.language_model.model.layers[0].mlp
    graph=None
    count=0
    failures=[]
    path=Path(out)/f'dense-{worker.rank}.jsonl'
    def verify(**kw):
        nonlocal graph,count
        if count>=3:
            return original(**kw)
        if graph is None:
            graph=DenseSession(mlp,worker.rank)
        def compare(x):
            nonlocal count
            outputs=graph.run(x)
            gate,_=mlp.gate_up_proj(x)
            act=mlp.act_fn(gate)
            down=mlp.down_proj
            # Original RowParallelLinear's local matmul, before cross-rank sum.
            partial=down.quant_method.apply(down,act,bias=None)
            result,_=down(act)
            logged={}
            for name,got,ref in zip(['gate','activation','partial','combined'],outputs,
                                    [gate,act,partial,result],strict=True):
                if ref.shape!=got.shape or ref.dtype!=got.dtype:
                    raise ValueError(f'{name} layout differs')
                diff=(got!=ref).sum().item()
                logged[name]=[diff,(got.float()-ref.float()).abs().max().item()]
                if diff:
                    failures.append((count,name,diff))
            with path.open('a') as f:
                print(json.dumps(dict(step=count,results=logged)),file=f)
            print('DENSE_COMPARE',worker.rank,count,logged,flush=True)
            count+=1
            return result
        if 'forward' in vars(mlp):
            raise RuntimeError('unexpected first FFN wrapper')
        mlp.forward=compare
        try:
            return original(**kw)
        finally:
            del mlp.forward
    def close():
        nonlocal graph
        graph=None
        arena.close()
        old_close()
        if count!=3 or failures:
            raise RuntimeError(f'Dense conformance count={count}, first differences={failures[:6]}')
    worker.verify_target=verify
    worker.close=close
