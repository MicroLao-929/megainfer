"""Trusted impact and cost assessment, separate from the proposal's claims."""
import ast
import json
import math
import re
from statistics import mean
from pathlib import Path
from hybridrsi.evaluation.paired import digest,require

ASSEMBLY="model/assembly.json"
SCHEDULE="model/schedule.json"
HOT_FILES={ASSEMBLY,SCHEDULE}


def descriptor(source, plan):
    data={"assembly":"cat"} if source is None else json.loads(source)
    require(set(data)=={"assembly"} and data["assembly"] in ("cat","stack"),"invalid assembly")
    require(plan in ("stagger","base"),"unknown queue")
    return dict(python=data["assembly"],queue=plan)


def risk(patch):
    edits=patch["edits"]
    if len(edits)!=1 or patch.get("members"):
        return "high"
    edit=edits[0]
    name=edit["file"]
    if name==ASSEMBLY:return "medium"
    if edit["action"]!="edit":return "high"
    a,b=edit['old'],edit['new']
    # Changes limited to comments, whitespace or the known non-escaping no-op.
    import textwrap
    if name.startswith(("host/","infer/")):
        try:
            if ast.dump(ast.parse(textwrap.dedent(a)))==ast.dump(ast.parse(textwrap.dedent(b))):
                return "low"
        except SyntaxError:
            pass
    if name=="infer/rank.py" and a!=b:
        marker="            route = nullcontext()\n"
        boundary="            with route, set_forward_context("
        if a.startswith(marker+"            if drafting:\n") and a.endswith(boundary):
            expected=a[len(marker):-len(boundary)]+"            else:\n    "+marker+boundary
            if b==expected:return "low"
    if name=="infer/mtp.py" and not re.search(
        r"kv|pages|cache|commit|weight|dist\.|all_reduce|group|stream|copy_|record|sync|router|torch\.ops|device",a+b,re.I):
        return "medium"
    return "high"


def estimate(items, resident, *, baseline=False, rates=None):
    """Estimate all planned branches; never assume the first candidate will win."""
    require(1<=len(items)<=3,"invalid batch")
    rates=rates or {}
    def cost(name,default):
        t=rates.get(name,[])
        return max(default,sorted(t)[math.ceil(.8*len(t))-1]) if t else default
    # Conservative defaults are calibrated against full 16 x 1024 cold arms.
    request=cost("request",23)
    seconds=cost("startup",280) if resident else 0
    for item in items:
        if resident:
            # Independent precision for each new B, six arms at most, three switches
            # in AB/BA/AB plus the transition to A. Quick checks and activation probes.
            seconds+=118*request + 6*request + 4*cost("switch",35)
        else:
            seconds+=6*cost("cold_arm",1010)
    if baseline:seconds+=cost("native",920)
    return math.ceil((seconds+cost("cleanup",100))/60)


def environment_compatible(cache,scope,baseline):
    """A cache entry never replaces an A/B observation or an independent final pair."""
    if not cache or not scope.get("complete") or cache.get("scope")!=digest(scope):
        return False
    native=cache.get("native",{})
    if native.get("verified") is not True or native.get("role")!="native" or native.get("host")!=scope["host"]:
        return False
    if native.get("dataset")!=baseline["dataset"] or native.get("timing_sha")!=cache.get("timing_sha"):
        return False
    if baseline["fingerprint"]!=cache.get("reference"):
        return False
    known=cache.get("a_ttft",0)
    return known>0 and abs(baseline["ttft_ms"]/known-1)<=.05


def ttft_pass(b,n):
    return b["ttft_ms"] <= 1.10*n["ttft_ms"]


def qualify_mode(level,previous,trial,scope_digest):
    require(level in ("low","medium","high"),"unknown impact")
    if not previous or previous.get("scope")!=scope_digest or previous.get("manifest")!=trial["binding"]["manifest"]:
        return "full"
    if previous.get("queue")!=trial["plan"] or not previous.get("proof"):return "full"
    return {"low":"reuse","medium":"delta","high":"full"}[level]
