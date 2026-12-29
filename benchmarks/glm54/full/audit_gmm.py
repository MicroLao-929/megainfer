"""Reconcile the first observed prefill/verification GMM pair on every rank."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'3rdparty/megakernel/python/blockrt/models/glm54'))
import mxfp4


def audit(run):
    if not (run/'complete').exists():
        raise ValueError('incomplete device run')
    report=[]
    for r in range(8):
        folder=run/f'gmm-{r}'
        methods={}
        for name in mxfp4.SPECS:
            a,b=[json.loads((folder/f'{phase}-{name}.json').read_text()) for phase in ('pre','target')]
            methods[name]=mxfp4.validate(name,a,b)
        report.append(methods)
    (run/'gmm-audit.json').write_text(json.dumps(report,indent=2))
    print('validated',len(report),'ranks')
    return report


if __name__=='__main__':
    audit(Path(sys.argv[1]))
