"""Two audited graph recipes. Only content-addressed recording methods are replaceable."""
from pathlib import Path
import ast
import hashlib
import json
import sys
import types

SOURCES=("dense.py","moe.py")
CLASSES=("Dense","MoE")
ALLOWED=(
    ("b969c5cad207b4ffd112192b4765540fe66a46f6fad3de13e606fa183c57fc61",
     "502a3c567548323acae75b5f5783beb61703ac042ee4693c8c28c41455f56e5e"),
    ("7a8ee27ae79234f6f13ffd0c6eb0d448c266e83c1edcf20d005891e9ceb8bb08",
     "27fa58642a55abad040f504c1029b84e417287eb3813901aef79beb253b8f782"),
)
FOLDER=Path("3rdparty/megakernel/python/blockrt/models/glm54")


def signature(files):
    hashes=tuple(hashlib.sha256(s).hexdigest() for s in files)
    if hashes not in ALLOWED:
        return ""
    return hashlib.sha256("".join(hashes).encode()).hexdigest()


def recipe_id(path):
    return signature([(Path(path)/FOLDER/n).read_bytes() for n in SOURCES])


def stage(spec,source):
    for item in spec["variants"]:
        key=item["variant"].get("builder")
        if not key:continue
        files=[(Path(item["repo"])/FOLDER/n).read_bytes() for n in SOURCES]
        if signature(files)!=key:raise ValueError("unregistered recording code")
        folder=source/"recipes"/key
        folder.mkdir(parents=True,exist_ok=True)
        for name,body in zip(SOURCES,files,strict=True):
            path=folder/name
            if path.exists() and path.read_bytes()!=body:raise ValueError("recipe changed")
            if not path.exists():path.write_bytes(body)


class Recipes:
    def __init__(self,spec,source):
        from blockrt.models.glm54 import dense,moe,prefix,target
        if not (prefix.Dense is dense.Dense is moe.Dense and target.MoE is moe.MoE):
            raise RuntimeError("stale recorder alias")
        self.classes=(dense.Dense,moe.MoE)
        self.plans={}
        self.selected=None
        for item in spec["variants"]:
            key=item["variant"].get("builder")
            if not key:continue
            folder=source/"recipes"/key
            files=[(folder/n).read_bytes() for n in SOURCES]
            if signature(files)!=key:raise ValueError("invalid recipe before import")
            methods=[]
            for module,cls,name,body in zip((dense,moe),CLASSES,SOURCES,files,strict=True):
                root=ast.parse(body)
                node,=[x for x in root.body if isinstance(x,ast.ClassDef) and x.name==cls]
                functions={}
                for entry in node.body:
                    if not isinstance(entry,ast.FunctionDef) or entry.name not in ("record","record_local","record_reduce"):
                        continue
                    if entry.decorator_list:raise ValueError("decorated recorder")
                    # Compile only registered functions into the original module globals.
                    # Constructors, imports, weights, and ContextVars keep their owner.
                    code=compile(ast.Module(body=[entry],type_ignores=[]),str(folder/name),"exec")
                    body_code,=[co for co in code.co_consts if isinstance(co,types.CodeType)]
                    functions[entry.name]=types.FunctionType(body_code,vars(module),entry.name)
                if "record" not in functions:raise RuntimeError("no record method")
                methods.append(functions)
            self.plans[key]=methods

    def bind(self,key):
        if not key or key not in self.plans:raise ValueError("unregistered builder")
        for cls,methods in zip(self.classes,self.plans[key],strict=True):
            for name in ("record","record_local","record_reduce"):
                if name in methods:setattr(cls,name,methods[name])
                elif name in vars(cls):delattr(cls,name)
        self.selected=key
        self.verify()

    def verify(self):
        for cls,methods in zip(self.classes,self.plans[self.selected],strict=True):
            for name,expected in methods.items():
                if getattr(cls,name) is not expected:raise RuntimeError("wrong recording code")
        return self.selected


def cache_identity(worker):
    pages=worker.pages
    if pages.live or pages.committed or pages.pinned:raise RuntimeError("live KV transaction")
    def tensor(x):
        if isinstance(x,(tuple,list)):return [tensor(y) for y in x]
        if isinstance(x,dict):return [(str(k),tensor(v)) for k,v in sorted(x.items(),key=lambda z:str(z[0]))]
        if x is None:return None
        return (x.untyped_storage().data_ptr(),x.storage_offset(),list(x.shape),list(x.stride()),str(x.dtype))
    payload=[tensor(pages.tables),pages.storage_signature()]
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


if __name__=="__main__":
    stage(json.loads(Path(sys.argv[1]).read_bytes()),Path(sys.argv[2]))
