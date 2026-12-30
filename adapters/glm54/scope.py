"""Trusted edit roots. A path is a logical identifier, never an arbitrary filesystem path."""
from __future__ import annotations
from pathlib import Path
import re
import json
import subprocess
from hybridrsi.workspace.changes import edit_text
from hybridrsi.workspace.git import validate_name

MK="3rdparty/megakernel"
HI="3rdparty/HybridInfer"
ROOTS={
 "infer":(HI,"hybridinfer/backends/vllm_ascend/glm54"),
 "engine":(HI,"hybridinfer"),
 "mk":(MK,"python/blockrt/models/glm54"),
 "rt":(MK,"python/blockrt"),
 "kernel":(MK,"python/megakernel"),
 "ops":(MK,"examples/operators"),
 "blade":(MK,"blade"),
 "model":(".","models/glm54"),
 "host":(".","benchmarks/glm54/full"),
}
NATIVE={".cpp",".h",".c",".cc",".hpp",".inc",".asc",".cmake",".cxx",".cu",".inl"}
EXTRA={".py",".json"}
DENIED={"__pycache__","tests","test","credentials","secrets","hooks"}
HOST={"stream_rank.py","stream_server.py","stream.py"}


def resolve(name):
    validate_name(name)
    group,sep,rel=name.partition("/")
    if group not in ROOTS or not sep or not re.fullmatch(r"[A-Za-z_0-9][\w./-]*",rel):
        raise ValueError("unknown source root")
    if DENIED.intersection(Path(rel).parts) or any(x.startswith(".") for x in Path(rel).parts):
        raise ValueError("protected path")
    repo,folder=ROOTS[group]
    if group=="host" and rel not in HOST:
        raise ValueError("protected measurement or verifier")
    if group=="engine" and rel.startswith("backends/vllm_ascend/glm54/"):
        raise ValueError("use infer alias")
    if group=="rt" and rel.startswith("models/glm54/"):
        raise ValueError("use mk alias")
    if name in {"engine/core/switch_transaction.py","infer/hot.py"}:
        raise ValueError("protected switching verifier")
    path=Path(rel)
    if path.suffix not in NATIVE|EXTRA and path.name!="CMakeLists.txt":
        raise ValueError("unsupported source type")
    return repo,folder+"/"+rel,(path.suffix in NATIVE or path.name=="CMakeLists.txt" or
                                group in ("ops","blade") or name.startswith("model/operators/"))


def permitted_creation(name):
    # New model-specific code belongs in the project. Existing model paths remain editable.
    if name.startswith(("infer/","mk/","host/")) or (not name.startswith("model/") and
            any(t in name.lower() for t in ("glm54","glm_54","glm5.4"))):
        raise ValueError("place new model-specific source under model/")


def catalog(root):
    out=[]
    for key,(repo,path) in ROOTS.items():
        names=subprocess.check_output(["git","-C",str(root/repo),"ls-files","--",path],text=True)
        for rel in names.splitlines():
            name=key+"/"+rel[len(path)+1:]
            try: resolve(name)
            except ValueError: continue
            out.append(name)
    return sorted(out)


def location(root,name):
    sub,rel,_=resolve(name)
    file=root/sub/rel
    if file.resolve()!=file or not file.is_file():
        raise ValueError("missing source or unsafe link")
    return file


PLAN_FILE="model/schedule.json"


def queue_plan(data):
    if data is None:
        return "base"
    doc=json.loads(data)
    if not isinstance(doc,dict) or set(doc)!={"queue"} or doc["queue"] not in ("base","stagger"):
        raise ValueError("invalid versioned queue plan")
    return doc["queue"]


def review(patch,content):
    for edit in patch["edits"]:
        name=edit["file"]
        resolve(name)
        if edit["action"]=="add":
            permitted_creation(name)
        if edit["action"]=="delete" and name.startswith("host/"):
            raise ValueError("cannot delete service adapter")
        old=content[name]["content"].encode() if name in content else None
        new=edit_text(old,edit)
        if name=="mk/moe.py":
            source=(new or b"").decode()
            removed=any(token in (old or b"").decode() and token not in source
                        for token in ("glm54_shared_add","glm54_combine"))
            if removed and "glm54_combine_shared_add" not in source:
                raise ValueError("needs independent proof for this new fusion")
        if name=="model/assembly.json":
            from .admission import descriptor
            if descriptor(new,"base")==descriptor(old,"base"):
                raise ValueError("unchanged assembly")
        if name==PLAN_FILE:
            if queue_plan(new)==queue_plan(old):
                raise ValueError("unchanged queue plan")
        if new is not None:
            # Keep process, filesystem and verdict control outside generated code.
            for token in ("subprocess","os.system","exec(","eval(","__import__", "import socket",
                          "requests.","shutil.","os.environ[","system(","popen(","dlopen(",
                          "weight_audit","/proc/","/dev/","NPU_POOL_","import pathlib","open(",
                          "importlib.","ctypes.","setattr(","builtins.","os.remove(","sys.modules"):
                if edit["old"].count(token)!=edit["new"].count(token):
                    raise ValueError("unreviewed side effect "+token)
    return True
