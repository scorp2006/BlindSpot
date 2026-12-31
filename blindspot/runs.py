"""Past runs on disk: runs/<start time>/ holds log.jsonl, run.json, cloud.bin and last.jpg.

The log is written line by line as things happen, so it survives a crash.
Runs contain camera images. They stay on this laptop and out of git.
"""
import json
import re
import time
from pathlib import Path

ID = re.compile(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d(_\d+)?")


class Runs:
    def __init__(self, root):
        self.root, self.id, self.log, self.t0 = Path(root), None, None, 0.0

    def note(self, event, **data):
        """Append one line to the current run's log, starting a run if needed."""
        if self.log is None:
            base = self.id = time.strftime("%Y-%m-%d_%H-%M-%S")
            n = 1
            while (self.root / self.id).exists():
                n += 1
                self.id = f"{base}_{n}"
            (self.root / self.id).mkdir(parents=True)
            self.log, self.t0 = open(self.root / self.id / "log.jsonl", "a", encoding="utf-8", buffering=1), time.time()
        row = dict(s=round(time.time() - self.t0, 2), event=event, **data)
        self.log.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def finish(self, state, cloud, jpg):
        """Save the finished run and return its id."""
        self.note("end", frames=state["frames"], vlm_calls=state["vlm_calls"], things=[t["label"] for t in state["things"]])
        d, state["seconds"] = self.root / self.id, round(time.time() - self.t0)
        (d / "cloud.bin").write_bytes(cloud)
        if jpg:
            (d / "last.jpg").write_bytes(jpg)
        (d / "run.json").write_text(json.dumps(state), encoding="utf-8")    # last: marks the run as complete
        self.log.close()
        self.log = None
        return self.id

    def file(self, run, name):
        """Path inside a saved run, or None. `run` comes from the web, so it must look like an id."""
        p = self.root / run / name
        return p if ID.fullmatch(run) and p.is_file() else None

    def list(self):
        out = []
        for p in sorted(self.root.glob("*/run.json"), reverse=True)[:50]:
            s = json.loads(p.read_text(encoding="utf-8"))
            out.append(dict(id=p.parent.name, seconds=s["seconds"], frames=s["frames"],
                            things=[t["label"] for t in s["things"]], alerts=sum(m["kind"] == "alert" for m in s["log"])))
        return out
