"""Materialize project-owned operators into a throw-away, pinned build export."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


def materialize(root,build):
    definitions={}
    source=root/"models/glm54/operators"
    if not source.exists():
        return definitions
    if source.resolve()!=source or not source.is_dir():
        raise ValueError("invalid project operator root")
    for folder in sorted(source.iterdir()):
        if not folder.is_dir():
            continue
        name=folder.name
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*",name):
            raise ValueError("invalid external operator name")
        if folder.is_symlink() or any(p.is_symlink() for p in folder.rglob("*")):
            raise ValueError("linked source")
        spec=json.loads((folder/"op.json").read_text())
        if spec.get("name")!=name or spec.get("kind") not in ("cube","vec","mix"):
            raise ValueError("operator name or unit")
        target=build/"examples/operators"/name
        if target.exists() or not (folder/"register").is_dir():
            raise ValueError("operator shadows existing implementation or lacks registration")
        files={}
        for p in sorted(folder.rglob("*")):
            if not p.is_file():
                continue
            rel=p.relative_to(root).as_posix()
            blob=subprocess.check_output(["git","-C",str(root),"show","HEAD:"+rel])
            if p.read_bytes()!=blob:
                raise ValueError("unlocked source")
            files[rel]=hashlib.sha256(blob).hexdigest()
        definitions[name]=dict(kind=spec["kind"],files=files)
        shutil.copytree(folder,target)
    return definitions


if __name__=="__main__":
    root,build,out=map(Path,sys.argv[1:])
    out.write_text(json.dumps(materialize(root.resolve(),build.resolve()),sort_keys=True))
