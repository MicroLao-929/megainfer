"""Declarative project policy. Importing this module never loads an accelerator runtime."""
from pathlib import Path

from hybridrsi.contracts import ProjectSpec, ExperimentPlan
from hybridrsi.store import get

ROOT=Path(__file__).resolve().parents[2]


class Project:
    def __init__(self, folder=None):
        self.folder=Path(folder or ROOT/"configs"/"glm54")
        self.spec=get(self.folder/"project.json")

    def describe(self):
        s=self.spec
        return ProjectSpec(s["project"],s["adapter"],get(self.folder/s["workload"]),
                           s["resources"],s["gates"],
                           {v["path"]:v["role"] for v in get(self.folder/"repositories.json")["repositories"]}).validate()

    def review(self, change):
        from tools.glm54_rsi.workspace import codefile,review_patch
        src=codefile(ROOT,change["file"]).read_text(encoding="utf8")
        review_patch(src,change)
        return {"accepted":True,"path":change["file"]}

    def plan(self, phase, versions):
        sequence={"screen":"AB","confirm":"N"+"AA"*3+"ABBAAB","final":"NBBNNB","qualification":"B"}
        roles={"N":"native","A":"incumbent","B":"candidate"}
        estimate={"screen":49,"confirm":285,"final":119,"qualification":36}
        return ExperimentPlan(phase,tuple(roles[x] for x in sequence[phase]),
                              "qualification" if phase=="qualification" else "arms",
                              estimate[phase],versions).validate()
