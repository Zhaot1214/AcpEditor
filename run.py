import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from time import perf_counter

from config import cfg, project_dir

STAGES = {
    "data": ("ACP.data",),
    "classifier": ("ACP.train",),
    "classifier-evaluate": ("ACP.train", "--final-evaluate"),
    "dapt": ("dapt.train",),
    "rl": ("rl.train",),
    "edit": ("edit.main",),
    "terminal-report": ("ACP.terminal_report",),
}
PIPELINE = ("classifier", "dapt", "rl", "edit")


def main():
    parser = argparse.ArgumentParser(description="Run the AcpEditor training and generation stages")
    parser.add_argument("stage", choices=(*STAGES, "all", "plan"))
    args = parser.parse_args(sys.argv[1:2])
    extra = sys.argv[2:]
    if extra and args.stage not in ("edit", "terminal-report", "all"):
        parser.error("this stage takes no extra arguments")
    if args.stage == "plan":
        print(" -> ".join(PIPELINE))
        print(json.dumps(asdict(cfg), ensure_ascii=False, indent=2, default=str))
        return
    if args.stage == "all":
        from ACP.data import load_formal_roots

        load_formal_roots()

    selected = PIPELINE if args.stage == "all" else (args.stage,)
    env = os.environ.copy()
    env.setdefault("USE_TF", "0")
    for index, stage in enumerate(selected, 1):
        forwarded = extra if stage in ("edit", "terminal-report") else []
        command = [sys.executable, "-m", *STAGES[stage], *forwarded]
        print(f"[RUN] {index}/{len(selected)} | {stage}", flush=True)
        started = perf_counter()
        subprocess.run(command, cwd=project_dir, check=True, env=env)
        print(f"[RUN] {stage} | done | time={perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
