from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from config import cfg


def _write_fasta(path, sequences):
    if len(set(sequences)) != len(sequences):
        raise ValueError("CD-HIT input contains duplicate sequences")
    with path.open("w", encoding="utf-8") as file:
        for index, sequence in enumerate(sequences):
            file.write(f">seq_{index}\n{sequence}\n")


def _run_cd_hit(command, directory):
    if not shutil.which(command[0]):
        raise RuntimeError(f"Command not found: {command[0]}; install it or update config.py")
    result = subprocess.run(command, cwd=directory, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"CD-HIT failed:\n{result.stderr[-2000:]}\n{result.stdout[-1000:]}")


def _homology_options():
    return [
        "-c",
        str(cfg.ident_cutoff),
        "-G",
        "1",
        "-n",
        str(cfg.cd_hit_word_length),
        "-aS",
        str(cfg.cov_cutoff),
        "-aL",
        str(cfg.cov_cutoff),
        "-l",
        str(cfg.min_length - 1),
        "-g",
        "1",
        "-d",
        "0",
        "-T",
        str(cfg.cd_hit_threads),
        "-M",
        "0",
    ]


def cd_hit_groups(sequences):

    size = len(sequences)
    if not size:
        return [], []
    with tempfile.TemporaryDirectory(prefix="acp_cdhit_groups_") as temporary:
        directory = Path(temporary)
        source, output = directory / "all.fasta", directory / "representatives.fasta"
        _write_fasta(source, sequences)
        _run_cd_hit(
            [
                *cfg.cd_hit_command,
                "-i",
                str(source),
                "-o",
                str(output),
                *_homology_options(),
            ],
            directory,
        )
        groups, representatives, members, representative = [], [], [], None
        with Path(f"{output}.clstr").open(encoding="utf-8") as file:
            for line in file:
                if line.startswith(">Cluster"):
                    if members:
                        groups.append(members)
                        representatives.append(representative)
                    members, representative = [], None
                    continue
                match = re.search(r">seq_(\d+)\.\.\.", line)
                if match is None:
                    raise RuntimeError(f"Cannot parse CD-HIT cluster member: {line.strip()}")
                index = int(match.group(1))
                members.append(index)
                if line.rstrip().endswith("*"):
                    representative = index
        if members:
            groups.append(members)
            representatives.append(representative)
    flat = [index for group in groups for index in group]
    if (
        len(flat) != size
        or set(flat) != set(range(size))
        or any(rep not in group for group, rep in zip(groups, representatives))
    ):
        raise RuntimeError("Incomplete CD-HIT cluster members or representatives")
    print(f"[CD-HIT] sequences={size} | clusters={len(groups)}", flush=True)
    return groups, representatives
