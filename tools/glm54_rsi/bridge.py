"""Transport only; a leased pool wrapper owns all hardware execution."""
import json
import re
import shlex
import subprocess
from pathlib import Path, PurePosixPath

from hybridrsi.store import Blocked


class Bridge:
    def __init__(self,cfg):
        self.cfg=cfg
        self.base=PurePosixPath(cfg["checkout"]).parent
        self.cpu=cfg["cpu_reader"]
        if not re.fullmatch(r"[0-9.]+",self.cpu):raise ValueError("invalid CPU endpoint")
        self.container=cfg["container"]
        self.share=cfg["share"]

    def shell(self,command,payload=None,timeout=240):
        remote=shlex.join(["docker","exec","-i","-w",self.share,self.container,"bash","-c",
                           "set -eo pipefail; export PYTHONDONTWRITEBYTECODE=1; "+command])
        r=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=9","root@"+self.cpu,remote],
                         input=payload,capture_output=True,timeout=timeout)
        if r.returncode:
            raise Blocked("container command failed: "+r.stderr.decode(errors="replace")[-750:])
        return r.stdout

    def workspace(self,**args):
        path=PurePosixPath(self.cfg["checkout"])/"tools/glm54_rsi/workspace.py"
        return json.loads(self.shell("python3 -B "+shlex.quote(str(path)),json.dumps(args).encode(),timeout=600))

    def json(self,name):
        return json.loads(self.read(name))

    def read(self,name):
        p=PurePosixPath(name)
        if not p.is_relative_to(self.base) or ".." in p.parts:raise ValueError("external file")
        return self.shell("cat -- "+shlex.quote(str(p)))

    def set_path(self,rid):
        root=shlex.quote(self.cfg["run"]+"/experiments")
        items=self.shell('for d in '+root+'/set.*/;do if test -f "$d/complete" && test -f "$d/receipt";then '
                         'printf "%s %s\\n" "$(head -1 "$d/receipt")" "$d"; fi; done').decode().splitlines()
        found=[line.split()[1].rstrip("/") for line in items if line.split()[0]==rid]
        if len(found)!=1:raise Blocked("missing or ambiguous experiment receipt")
        return found[0]
