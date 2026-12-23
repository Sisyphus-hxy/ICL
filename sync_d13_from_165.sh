#!/usr/bin/env bash
# Sync exp_d/d13* (code + ckpts), transitive exp_d code/ckpt dependencies,
# and needed LIBERO + DROID caches from hl@10.132.26.165 via resumable rsync.
#
# Uses SSH ControlMaster multiplexing so you only enter the SSH password ONCE.
#
# Recommended usage:
#   1) Inspect remote plan & sizes first (read-only, no files copied):
#        bash sync_d13_from_165.sh --plan
#   2) Execute full resumable rsync:
#        bash sync_d13_from_165.sh
#   3) Dry-run rsync without modifying local files:
#        bash sync_d13_from_165.sh --dry-run

set -euo pipefail

# ---------------- Defaults (override via env or CLI flags) ----------------
REMOTE_HOST="${REMOTE_HOST:-hl@10.132.26.165}"
REMOTE_PORT="${REMOTE_PORT:-22}"
REMOTE_ROOT="${REMOTE_ROOT:-/data2/huangxiangyun/project/icl}"
LOCAL_ROOT="${LOCAL_ROOT:-/data4/buaahuangxiangyun/project/icl}"
TARGET_GLOB="${TARGET_GLOB:-d13*}"
SSH_EXTRA_OPTS="${SSH_EXTRA_OPTS:-}"
RSYNC_BWLIMIT="${RSYNC_BWLIMIT:-0}"
MAX_RETRIES="${MAX_RETRIES:-5}"

MODE_PLAN=0
MODE_DRY_RUN=0
SKIP_CACHES=0
SKIP_LIBERO=0
SKIP_DROID=0
ALL_DROID_CACHES=0
ONLY_REF_LIBERO=0
INCLUDE_RAW_DROID=0
SKIP_ROLLOUTS=0
SIZE_ONLY=0
USE_MULTIPLEX=1
EXTRA_PATHS=()

usage() {
  cat <<'EOF'
Usage: bash sync_d13_from_165.sh [OPTIONS]

Pull exp_d/d13* code & checkpoints from hl@10.132.26.165:/data2/huangxiangyun/project/icl,
automatically trace transitive exp_d code/ckpt dependencies, and pull needed LIBERO & DROID caches.

Options:
  --plan                  Read-only remote discovery: print exact sync plan & sizes, do NOT copy.
  -n, --dry-run           Run discovery + rsync --dry-run (no local files modified).
  --target GLOB           Target directory glob under exp_d/ (default: "d13*").
  --skip-caches           Skip all caches/datasets (sync only exp_d/d13* + transitive code/ckpts).
  --skip-libero           Skip LIBERO caches and datasets.
  --skip-droid            Skip DROID caches.
  --all-droid-caches      Include ALL remote caches/*droid* dirs (even if not explicitly referenced).
  --only-ref-libero       Sync only LIBERO caches explicitly referenced by d13* (default: all caches/*libero*).
  --include-raw-droid     Also sync raw datasets/droid* if referenced (off by default to avoid ~415GB videos).
  --skip-rollouts         Exclude layout_*/ and *.mp4 under exp_d/d13*/outputs/.
  --extra REL_PATH        Add an extra repo-relative path to sync (may be repeated).
  --size-only             Pass --size-only to rsync (skip files with identical size even if mtime differs).
  --bwlimit KBPS          Limit rsync bandwidth in KiB/s (default: 0 = unlimited).
  --max-retries N         Retry attempts per rsync item on transient network errors (default: 5).
  --no-multiplex          Disable SSH ControlMaster multiplexing (will prompt password per command).
  -h, --help              Show this help message.

Environment overrides:
  REMOTE_HOST      (default: hl@10.132.26.165)
  REMOTE_PORT      (default: 22)
  REMOTE_ROOT      (default: /data2/huangxiangyun/project/icl)
  LOCAL_ROOT       (default: /data4/buaahuangxiangyun/project/icl)
  SSH_EXTRA_OPTS   (optional extra ssh flags, e.g. "-i ~/.ssh/id_ed25519")
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --plan|--inspect|--discover-only) MODE_PLAN=1; shift ;;
    -n|--dry-run)                     MODE_DRY_RUN=1; shift ;;
    --target)                         TARGET_GLOB="${2:?missing value for --target}"; shift 2 ;;
    --skip-caches)                    SKIP_CACHES=1; shift ;;
    --skip-libero)                    SKIP_LIBERO=1; shift ;;
    --skip-droid)                     SKIP_DROID=1; shift ;;
    --all-droid-caches)               ALL_DROID_CACHES=1; shift ;;
    --only-ref-libero)                ONLY_REF_LIBERO=1; shift ;;
    --include-raw-droid)              INCLUDE_RAW_DROID=1; shift ;;
    --skip-rollouts)                  SKIP_ROLLOUTS=1; shift ;;
    --extra)                          EXTRA_PATHS+=("${2:?missing value for --extra}"); shift 2 ;;
    --size-only)                      SIZE_ONLY=1; shift ;;
    --bwlimit)                        RSYNC_BWLIMIT="${2:?missing value for --bwlimit}"; shift 2 ;;
    --max-retries)                    MAX_RETRIES="${2:?missing value for --max-retries}"; shift 2 ;;
    --no-multiplex)                   USE_MULTIPLEX=0; shift ;;
    -h|--help)                        usage; exit 0 ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

for cmd in ssh rsync python3; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "ERROR: Required command not found: ${cmd}" >&2
    exit 1
  fi
done

if [[ ! -d "${LOCAL_ROOT}" ]]; then
  echo "ERROR: Local root does not exist: ${LOCAL_ROOT}" >&2
  exit 1
fi

mkdir -p "${LOCAL_ROOT}/logs"
PLAN_JSON="${LOCAL_ROOT}/logs/sync_d13_plan.json"
MANIFEST_TSV="$(mktemp /tmp/sync_d13_manifest_XXXXXX.tsv)"
CTRL_SOCK="/tmp/ssh_d13_$(id -u)_$$.sock"

KNOWN_HOSTS_FILE="${HOME}/.ssh/known_hosts"
if ! (mkdir -p "${HOME}/.ssh" 2>/dev/null && chmod 700 "${HOME}/.ssh" 2>/dev/null && test -w "${HOME}/.ssh"); then
  KNOWN_HOSTS_FILE="${LOCAL_ROOT}/logs/.ssh_known_hosts"
fi

SSH_BASE_OPTS=(
  -p "${REMOTE_PORT}"
  -o StrictHostKeyChecking=accept-new
  -o "UserKnownHostsFile=${KNOWN_HOSTS_FILE}"
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=6
  -o ConnectTimeout=20
)
if [[ -n "${SSH_EXTRA_OPTS}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${SSH_EXTRA_OPTS})
  SSH_BASE_OPTS+=("${EXTRA_ARR[@]}")
fi

cleanup() {
  if [[ "${USE_MULTIPLEX}" -eq 1 && -S "${CTRL_SOCK}" ]]; then
    ssh "${SSH_BASE_OPTS[@]}" -o ControlPath="${CTRL_SOCK}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  fi
  rm -f "${CTRL_SOCK}" "${MANIFEST_TSV}"
}
trap cleanup EXIT

open_ssh_master() {
  if [[ "${USE_MULTIPLEX}" -ne 1 ]]; then
    return 0
  fi
  if [[ -S "${CTRL_SOCK}" ]] && ssh "${SSH_BASE_OPTS[@]}" -o ControlPath="${CTRL_SOCK}" -O check "${REMOTE_HOST}" >/dev/null 2>&1; then
    return 0
  fi
  rm -f "${CTRL_SOCK}"
  echo "[SSH] Connecting to ${REMOTE_HOST}:${REMOTE_PORT} (ControlMaster; password needed once)..."
  # NOTE: Do NOT combine -M with -o ControlMaster=yes (OpenSSH treats two master flags as ControlMaster=ask!)
  ssh "${SSH_BASE_OPTS[@]}" -o ControlMaster=yes -o ControlPath="${CTRL_SOCK}" -Nf "${REMOTE_HOST}"
  echo "[SSH] Multiplexed session established."
}

run_ssh() {
  if [[ "${USE_MULTIPLEX}" -eq 1 ]]; then
    open_ssh_master
    ssh "${SSH_BASE_OPTS[@]}" -o ControlMaster=no -o ControlPath="${CTRL_SOCK}" -o BatchMode=yes "${REMOTE_HOST}" "$@"
  else
    ssh "${SSH_BASE_OPTS[@]}" "${REMOTE_HOST}" "$@"
  fi
}

build_rsync_rsh() {
  local parts=(ssh "${SSH_BASE_OPTS[@]}")
  if [[ "${USE_MULTIPLEX}" -eq 1 ]]; then
    parts+=(-o ControlMaster=no -o "ControlPath=${CTRL_SOCK}" -o BatchMode=yes)
  fi
  local out=""
  local p
  for p in "${parts[@]}"; do
    out+="$(printf '%q ' "${p}")"
  done
  printf '%s' "${out% }"
}

echo "========================================================================"
echo " Sync exp_d/${TARGET_GLOB} + Dependencies + LIBERO/DROID Caches"
echo "------------------------------------------------------------------------"
echo " Remote : ${REMOTE_HOST}:${REMOTE_ROOT}"
echo " Local  : ${LOCAL_ROOT}"
echo " Disk   : $(df -h "${LOCAL_ROOT}" | awk 'NR==2 {printf "%s free / %s total (%s used)", $4, $2, $5}')"
echo " Mode   : $(if (( MODE_PLAN )); then echo "PLAN ONLY (read-only)"; elif (( MODE_DRY_RUN )); then echo "RSYNC DRY-RUN"; else echo "LIVE SYNC"; fi)"
echo "========================================================================"

open_ssh_master

echo "[1/4] Verifying remote environment..."
run_ssh "test -d '${REMOTE_ROOT}' && command -v rsync >/dev/null && command -v python3 >/dev/null && echo \"Remote OK: \$(hostname)\""

echo "[2/4] Scanning remote exp_d/${TARGET_GLOB}, transitive imports, ckpts, LIBERO & DROID caches..."
run_ssh "python3 - '${REMOTE_ROOT}' '${TARGET_GLOB}'" > "${PLAN_JSON}" <<'PY_REMOTE'
import ast
import fnmatch
import json
import os
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

remote_root = Path(sys.argv[1]).resolve()
target_glob = sys.argv[2]

TEXT_CODE_EXTS = {".py", ".sh", ".sbatch", ".bash", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
TEXT_META_EXTS = TEXT_CODE_EXTS | {".json", ".md", ".txt"}
MAX_SCAN_BYTES = 5 * 1024 * 1024  # 5 MB

GENERIC_OUTPUT_BUCKETS = {
    "outputs",
    "outputs/pretrain",
    "outputs/policies",
    "outputs/eval",
    "outputs/logs",
    "outputs/repr",
    "outputs/diagnostics",
    "outputs/phase0",
    "outputs/figures",
}


def du_bytes(path: Path) -> int:
    try:
        out = subprocess.check_output(
            ["du", "-sbL", str(path)], stderr=subprocess.DEVNULL, text=True
        )
        return int(out.strip().split()[0])
    except Exception:
        try:
            st = path.stat()
            return int(st.st_size)
        except Exception:
            return -1


def list_entries_with_size(parent: Path):
    res = []
    if not parent.is_dir():
        return res
    for entry in sorted(parent.iterdir(), key=lambda p: p.name):
        if entry.name.startswith("."):
            continue
        is_dir = entry.is_dir()
        res.append(
            {
                "name": entry.name,
                "rel": str(entry.relative_to(remote_root)),
                "is_dir": is_dir,
                "is_symlink": entry.is_symlink(),
                "realpath": str(entry.resolve()),
                "size_bytes": du_bytes(entry),
            }
        )
    return res


exp_d_dir = remote_root / "exp_d"
all_exp_d_dirs = (
    sorted([p.name for p in exp_d_dir.iterdir() if p.is_dir() and not p.name.startswith(".")])
    if exp_d_dir.is_dir()
    else []
)

target_dirs = [d for d in all_exp_d_dirs if fnmatch.fnmatch(d, target_glob)]
if not target_dirs:
    target_dirs = [d for d in all_exp_d_dirs if fnmatch.fnmatch(d.lower(), f"*{target_glob.lower()}*")]

print(f"  [remote] matched target dirs: {target_dirs}", file=sys.stderr, flush=True)
print("  [remote] inventorying caches/ and datasets/ sizes...", file=sys.stderr, flush=True)
remote_caches = list_entries_with_size(remote_root / "caches")
remote_libero_ds = list_entries_with_size(remote_root / "bpp" / "datasets" / "libero")
remote_datasets = list_entries_with_size(remote_root / "datasets")
print(
    f"  [remote] found {len(remote_caches)} caches, {len(remote_libero_ds)} libero dataset dirs; tracing imports & paths...",
    file=sys.stderr,
    flush=True,
)

cache_names = [c["name"] for c in remote_caches]
libero_ds_names = [d["name"] for d in remote_libero_ds]


def collect_py_imports(py_path: Path):
    exp_d_mods = set()
    exp_mods = set()
    dinov2_mods = set()
    try:
        src = py_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return exp_d_mods, exp_mods, dinov2_mods, ""
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if len(parts) >= 2 and parts[0] == "exp_d":
                        exp_d_mods.add(parts[1])
                    elif len(parts) >= 2 and parts[0] == "exp":
                        exp_mods.add(parts[1])
                    elif len(parts) >= 2 and parts[0] == "dinov2":
                        dinov2_mods.add(parts[1])
                    elif parts[0] and re.fullmatch(r"e\d+[a-z0-9_]*", parts[0]):
                        exp_mods.add(parts[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    parts = node.module.split(".")
                    if len(parts) >= 2 and parts[0] == "exp_d":
                        exp_d_mods.add(parts[1])
                    elif len(parts) == 1 and parts[0] == "exp_d":
                        for alias in node.names:
                            if alias.name != "*":
                                exp_d_mods.add(alias.name)
                    elif len(parts) >= 2 and parts[0] == "exp":
                        exp_mods.add(parts[1])
                    elif len(parts) >= 2 and parts[0] == "dinov2":
                        dinov2_mods.add(parts[1])
                    elif parts[0] and re.fullmatch(r"e\d+[a-z0-9_]*", parts[0]):
                        exp_mods.add(parts[0])
    except SyntaxError:
        for m in re.finditer(r"\b(?:from|import)\s+exp_d\.([A-Za-z0-9_]+)", src):
            exp_d_mods.add(m.group(1))
        for m in re.finditer(r"\b(?:from|import)\s+dinov2\.([A-Za-z0-9_]+)", src):
            dinov2_mods.add(m.group(1))
    return exp_d_mods, exp_mods, dinov2_mods, src


def collect_shell_refs(text: str):
    exp_d_mods = set()
    dinov2_files = set()
    for m in re.finditer(r"\bexp_d[./]([A-Za-z0-9_]+)", text):
        if m.group(1) in all_exp_d_dirs:
            exp_d_mods.add(m.group(1))
    for m in re.finditer(r"\bdinov2/([A-Za-z0-9_]+\.(?:py|sh))", text):
        dinov2_files.add(m.group(1))
    return exp_d_mods, dinov2_files


# 1) Build transitive exp_d code closure starting from target_dirs
visited_exp_d = set()
transitive_exp_d = set()
referenced_exp_mods = set()
referenced_dinov2_files = set()
queue = deque(target_dirs)

while queue:
    mod = queue.popleft()
    if mod in visited_exp_d:
        continue
    mod_dir = exp_d_dir / mod
    if not mod_dir.is_dir():
        continue
    visited_exp_d.add(mod)
    if mod not in target_dirs:
        transitive_exp_d.add(mod)

    for root, dirs, files in os.walk(mod_dir):
        dirs[:] = [
            d
            for d in dirs
            if d not in {"outputs", "__pycache__", ".git", ".rsync-partial"}
            and not d.startswith(".")
        ]
        for fname in files:
            fpath = Path(root) / fname
            ext = fpath.suffix.lower()
            if ext == ".py":
                ed, em, dm, _ = collect_py_imports(fpath)
                referenced_exp_mods |= em
                for dmod in dm:
                    if (remote_root / "dinov2" / f"{dmod}.py").is_file():
                        referenced_dinov2_files.add(f"dinov2/{dmod}.py")
                for sub in ed:
                    if sub in all_exp_d_dirs and sub not in visited_exp_d:
                        queue.append(sub)
            elif ext in {".sh", ".sbatch", ".bash"}:
                try:
                    if fpath.stat().st_size <= MAX_SCAN_BYTES:
                        txt = fpath.read_text(encoding="utf-8", errors="ignore")
                        ed, df = collect_shell_refs(txt)
                        for sub in ed:
                            if sub not in visited_exp_d:
                                queue.append(sub)
                        for f in df:
                            if (remote_root / "dinov2" / f).is_file():
                                referenced_dinov2_files.add(f"dinov2/{f}")
                except Exception:
                    pass


# 2) Simple AST constant + Path-expression resolver across visited exp_d modules
def eval_node(node, env, file_rel_dir: str):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (str, int, float)):
            return node.value
        return None
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue):
                ev = eval_node(v.value, env, file_rel_dir)
                if ev is None:
                    return None
                parts.append(str(ev))
            else:
                return None
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = eval_node(node.left, env, file_rel_dir)
        right = eval_node(node.right, env, file_rel_dir)
        if isinstance(left, str) and isinstance(right, (str, int)):
            r = str(right).lstrip("/")
            if left in {"", "."}:
                return r
            return f"{left.rstrip('/')}/{r}"
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = eval_node(node.left, env, file_rel_dir)
        right = eval_node(node.right, env, file_rel_dir)
        if isinstance(left, str) and isinstance(right, str):
            return left + right
        return None
    if isinstance(node, ast.Attribute):
        if node.attr == "parent":
            base = eval_node(node.value, env, file_rel_dir)
            if isinstance(base, str):
                if base in {"", "."}:
                    return ""
                p = Path(base).parent
                return "" if str(p) == "." else str(p)
        return None
    if isinstance(node, ast.Call):
        func_name = None
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        if func_name == "resolve" and isinstance(node.func, ast.Attribute):
            return eval_node(node.func.value, env, file_rel_dir)
        if func_name == "Path" and len(node.args) == 1:
            if isinstance(node.args[0], ast.Name) and node.args[0].id == "__file__":
                return f"{file_rel_dir}/__file__"
            v = eval_node(node.args[0], env, file_rel_dir)
            if isinstance(v, str):
                return v
        if func_name == "join" and len(node.args) >= 2:
            vals = [eval_node(a, env, file_rel_dir) for a in node.args]
            if all(isinstance(v, str) for v in vals):
                cleaned = [vals[0].rstrip("/")] + [v.strip("/") for v in vals[1:]]
                return "/".join([c for c in cleaned if c != ""])
        return None
    return None


module_envs = {}
py_files_by_mod = {}
for m in sorted(visited_exp_d):
    mdir = exp_d_dir / m
    py_list = []
    for root, dirs, files in os.walk(mdir):
        dirs[:] = [d for d in dirs if d not in {"outputs", "__pycache__", ".git"} and not d.startswith(".")]
        for fname in sorted(files):
            if fname.endswith(".py"):
                py_list.append(Path(root) / fname)
    # Put __init__.py first
    py_list.sort(key=lambda p: (0 if p.name == "__init__.py" else 1, str(p)))
    py_files_by_mod[m] = py_list


def py_file_to_dotted(pyf: Path) -> str:
    rel = pyf.relative_to(remote_root)
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


# 6 fixed-point passes to resolve deep re-export chains (e.g., d0 -> d2 -> d3 -> ... -> d13)
ast_paths_target = set()
ast_paths_transitive = set()

NUM_AST_PASSES = 6
for pass_idx in range(NUM_AST_PASSES):
    for m in sorted(visited_exp_d):
        is_target = m in target_dirs
        pkg_dotted = f"exp_d.{m}"
        for pyf in py_files_by_mod[m]:
            try:
                src = pyf.read_text(encoding="utf-8", errors="ignore")
                tree = ast.parse(src)
            except Exception:
                continue
            file_rel_dir = str(pyf.parent.relative_to(remote_root))
            dotted = py_file_to_dotted(pyf)
            mod_env = module_envs.setdefault(dotted, {})
            local_env = dict(module_envs.get(pkg_dotted, {}))
            local_env.update(mod_env)
            local_env.setdefault("REPO_ROOT", "")
            local_env.setdefault("EXP_ROOT", "exp")
            for node in tree.body:
                if isinstance(node, ast.ImportFrom):
                    src_dotted = None
                    if node.level == 0 and node.module:
                        src_dotted = node.module
                    elif node.level == 1:
                        src_dotted = f"{pkg_dotted}.{node.module}" if node.module else pkg_dotted
                    if src_dotted and src_dotted in module_envs:
                        src_env = module_envs[src_dotted]
                        for alias in node.names:
                            if alias.name == "*":
                                local_env.update(src_env)
                                mod_env.update(src_env)
                            elif alias.name in src_env:
                                bound = alias.asname or alias.name
                                local_env[bound] = src_env[alias.name]
                                mod_env[bound] = src_env[alias.name]
                elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    val = eval_node(node.value, local_env, file_rel_dir)
                    if val is not None:
                        local_env[node.targets[0].id] = val
                        mod_env[node.targets[0].id] = val
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                    val = eval_node(node.value, local_env, file_rel_dir)
                    if val is not None:
                        local_env[node.target.id] = val
                        mod_env[node.target.id] = val

            if pass_idx == NUM_AST_PASSES - 1:
                bucket = ast_paths_target if is_target else ast_paths_transitive
                for n in ast.walk(tree):
                    if isinstance(n, (ast.Name, ast.BinOp, ast.Call, ast.Constant, ast.JoinedStr)):
                        val = eval_node(n, local_env, file_rel_dir)
                        if isinstance(val, str) and ("/" in val or val in cache_names):
                            bucket.add(val)


# 3) Regex scan over target_dirs (code + outputs metadata) AND transitive code
regex_paths_target = set()
regex_paths_transitive = set()
external_paths = set()
mentions_droid_in_target = False

remote_root_str = str(remote_root).rstrip("/")
ABS_ROOT_RE = re.compile(re.escape(remote_root_str) + r"/([A-Za-z0-9_.\-/]+)")
REL_PATH_RE = re.compile(
    r"""(?<![A-Za-z0-9_./\-])((?:caches|bpp/datasets/libero|bpp/checkpoints|dinov2/model|datasets|exp/e[0-9a-z_]+/outputs|exp_d/[A-Za-z0-9_]+/outputs)[A-Za-z0-9_.\-/]*)"""
)
EXT_ABS_RE = re.compile(r"""(?<![A-Za-z0-9_.\-/])(/(?:data\d*|home|mnt|scratch|nfs|ssd)/[A-Za-z0-9_.\-/]+)""")
DROID_WORD_RE = re.compile(r"\bdroid\b", re.IGNORECASE)


def scan_text(text: str, is_target: bool):
    global mentions_droid_in_target
    bucket = regex_paths_target if is_target else regex_paths_transitive
    if is_target and DROID_WORD_RE.search(text):
        mentions_droid_in_target = True

    for m in ABS_ROOT_RE.finditer(text):
        p = m.group(1).rstrip("/.,:;'\")}]")
        if p:
            bucket.add(p)

    for m in REL_PATH_RE.finditer(text):
        p = m.group(1).rstrip("/.,:;'\")}]")
        if p:
            bucket.add(p)

    # Exact boundary-safe match against actual remote cache & libero dataset names
    for cname in cache_names:
        if len(cname) >= 4 and re.search(r"(?<![A-Za-z0-9_])" + re.escape(cname) + r"(?![A-Za-z0-9_])", text):
            bucket.add(f"caches/{cname}")
    for lname in libero_ds_names:
        if len(lname) >= 4 and re.search(r"(?<![A-Za-z0-9_])" + re.escape(lname) + r"(?![A-Za-z0-9_])", text):
            bucket.add(f"bpp/datasets/libero/{lname}")

    if is_target:
        for m in EXT_ABS_RE.finditer(text):
            ep = m.group(1).rstrip("/.,:;'\")}]")
            if ep.startswith(remote_root_str + "/") or ep == remote_root_str:
                continue
            if re.search(r"(droid|libero|dinov2|cache|exp_d|\.pt$|\.pth$|\.ckpt$|\.hdf5$)", ep, re.IGNORECASE):
                if os.path.exists(ep):
                    external_paths.add(ep)


for m in sorted(visited_exp_d):
    is_target = m in target_dirs
    mdir = exp_d_dir / m
    for root, dirs, files in os.walk(mdir):
        if is_target:
            dirs[:] = [
                d
                for d in dirs
                if d not in {"__pycache__", ".git", ".rsync-partial"}
                and not d.startswith(".")
                and not d.startswith("layout_")
            ]
        else:
            dirs[:] = [
                d
                for d in dirs
                if d not in {"outputs", "__pycache__", ".git", ".rsync-partial"}
                and not d.startswith(".")
            ]
        for fname in files:
            fpath = Path(root) / fname
            ext = fpath.suffix.lower()
            allowed = TEXT_META_EXTS if is_target else TEXT_CODE_EXTS
            if ext not in allowed:
                continue
            try:
                if fpath.stat().st_size > MAX_SCAN_BYTES:
                    continue
                txt = fpath.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            scan_text(txt, is_target=is_target)


# 4) Normalize & classify all discovered repo-relative paths
def normalize_rel(raw: str):
    s = raw.strip().strip("\"'`")
    if s.startswith(remote_root_str + "/"):
        s = s[len(remote_root_str) + 1 :]
    s = s.lstrip("./").rstrip("/")
    if not s or ".." in s.split("/"):
        return None
    return s


target_raw = ast_paths_target | regex_paths_target
trans_raw = ast_paths_transitive | regex_paths_transitive

caches_ref = set()
libero_ds_ref = set()
raw_droid_ref = set()
cross_module_artifacts = set()
aux_data_ref = set()


def classify_candidate(raw: str, from_target: bool):
    rel = normalize_rel(raw)
    if not rel:
        return
    parts = rel.split("/")

    # caches/<name>/... -> always promote to caches/<name> if it exists on remote
    if parts[0] == "caches" and len(parts) >= 2:
        top = f"caches/{parts[1]}"
        if (remote_root / top).exists():
            caches_ref.add(top)
        return

    # bpp/datasets/libero/<subdir>/...
    if len(parts) >= 4 and parts[:3] == ["bpp", "datasets", "libero"]:
        top = f"bpp/datasets/libero/{parts[3]}"
        if (remote_root / top).exists():
            libero_ds_ref.add(top)
        return

    # datasets/<name>/... (raw DROID, etc.)
    if parts[0] == "datasets" and len(parts) >= 2:
        top = f"datasets/{parts[1]}"
        if "droid" in parts[1].lower() and (remote_root / top).exists():
            raw_droid_ref.add(top)
        return

    # dinov2/model/...
    if len(parts) >= 2 and parts[:2] == ["dinov2", "model"]:
        top = "/".join(parts[:3]) if len(parts) >= 3 else "dinov2/model"
        if (remote_root / top).exists():
            aux_data_ref.add(top)
        return

    # bpp/checkpoints/...
    if len(parts) >= 3 and parts[:2] == ["bpp", "checkpoints"]:
        p = "/".join(parts[:3])
        if (remote_root / p).exists():
            aux_data_ref.add(p)
        return

    # exp/eXX/outputs/... (clip caches, subset manifests, etc.)
    if len(parts) >= 4 and parts[0] == "exp" and parts[2] == "outputs":
        full = remote_root / rel
        if full.exists():
            aux_data_ref.add(rel)
        return

    # exp_d/<other>/outputs/... (ONLY when referenced by target d13* itself!)
    if from_target and len(parts) >= 3 and parts[0] == "exp_d" and parts[2] == "outputs":
        other_mod = parts[1]
        if other_mod in target_dirs:
            return  # already synced in full with target_dirs
        sub_after_mod = "/".join(parts[2:])
        if sub_after_mod in GENERIC_OUTPUT_BUCKETS:
            return
        full = remote_root / rel
        if full.exists():
            cross_module_artifacts.add(rel)
        return


for r in target_raw:
    classify_candidate(r, from_target=True)
for r in trans_raw:
    classify_candidate(r, from_target=False)


def prune_nested_dirs(rel_paths):
    """Remove children whose ancestor directory is already in the set."""
    ordered = sorted(rel_paths, key=lambda s: (len(s.split("/")), s))
    kept = []
    for p in ordered:
        if any(p.startswith(k + "/") for k in kept if (remote_root / k).is_dir()):
            continue
        kept.append(p)
    return kept


def describe_paths(rel_paths):
    items = []
    for rel in prune_nested_dirs(rel_paths):
        full = remote_root / rel
        if not full.exists():
            continue
        items.append(
            {
                "rel": rel,
                "is_dir": full.is_dir(),
                "size_bytes": du_bytes(full),
            }
        )
    return items


# Describe target dirs, transitive code dirs, and discovered artifacts
target_items = describe_paths([f"exp_d/{d}" for d in sorted(target_dirs)])
transitive_code_items = []
for mod in sorted(transitive_exp_d):
    full = remote_root / "exp_d" / mod
    # Compute code-only size roughly (excluding outputs/)
    code_bytes = 0
    for root, dirs, files in os.walk(full):
        dirs[:] = [d for d in dirs if d not in {"outputs", "__pycache__", ".git"} and not d.startswith(".")]
        for fn in files:
            try:
                code_bytes += (Path(root) / fn).stat().st_size
            except Exception:
                pass
    transitive_code_items.append({"rel": f"exp_d/{mod}", "is_dir": True, "size_bytes": code_bytes})

exp_code_items = []
for emod in sorted(referenced_exp_mods):
    p = remote_root / "exp" / emod
    if p.is_dir():
        exp_code_items.append({"rel": f"exp/{emod}", "is_dir": True, "size_bytes": -1})

dinov2_code_items = describe_paths(sorted(referenced_dinov2_files))
cross_ckpt_items = describe_paths(cross_module_artifacts)
aux_data_items = describe_paths(aux_data_ref)
libero_ds_items = describe_paths(libero_ds_ref)
raw_droid_items = describe_paths(raw_droid_ref)

libero_caches_ref = sorted([c for c in caches_ref if "libero" in c.lower()])
droid_caches_ref = sorted([c for c in caches_ref if "droid" in c.lower()])
other_caches_ref = sorted([c for c in caches_ref if c not in libero_caches_ref and c not in droid_caches_ref])

external_items = []
for ep in sorted(external_paths):
    p = Path(ep)
    external_items.append({"abs": ep, "is_dir": p.is_dir(), "size_bytes": du_bytes(p)})

plan = {
    "remote_root": str(remote_root),
    "target_glob": target_glob,
    "all_remote_exp_d": all_exp_d_dirs,
    "target_dirs": target_items,
    "transitive_exp_d_code": transitive_code_items,
    "referenced_exp_code": exp_code_items,
    "referenced_dinov2_files": dinov2_code_items,
    "cross_module_artifacts": cross_ckpt_items,
    "aux_data": aux_data_items,
    "libero_caches_referenced": describe_paths(libero_caches_ref),
    "droid_caches_referenced": describe_paths(droid_caches_ref),
    "other_caches_referenced": describe_paths(other_caches_ref),
    "libero_datasets_referenced": libero_ds_items,
    "raw_droid_datasets_referenced": raw_droid_items,
    "mentions_droid_in_target": mentions_droid_in_target,
    "remote_inventory": {
        "caches": remote_caches,
        "libero_datasets": remote_libero_ds,
        "datasets": remote_datasets,
    },
    "external_paths": external_items,
}
print(json.dumps(plan, indent=2))
PY_REMOTE

echo "[3/4] Comparing remote plan against local ${LOCAL_ROOT}..."
EXTRA_PATHS_JOINED=""
if (( ${#EXTRA_PATHS[@]} > 0 )); then
  EXTRA_PATHS_JOINED="$(printf '%s\n' "${EXTRA_PATHS[@]}")"
fi

python3 - "${PLAN_JSON}" "${LOCAL_ROOT}" "${MANIFEST_TSV}" \
  "${SKIP_CACHES}" "${SKIP_LIBERO}" "${SKIP_DROID}" "${ALL_DROID_CACHES}" \
  "${ONLY_REF_LIBERO}" "${INCLUDE_RAW_DROID}" "${EXTRA_PATHS_JOINED}" <<'PY_LOCAL'
import json
import os
import subprocess
import sys
from pathlib import Path

plan_path = Path(sys.argv[1])
local_root = Path(sys.argv[2]).resolve()
manifest_tsv = Path(sys.argv[3])
skip_caches = bool(int(sys.argv[4]))
skip_libero = bool(int(sys.argv[5]))
skip_droid = bool(int(sys.argv[6]))
all_droid_caches = bool(int(sys.argv[7]))
only_ref_libero = bool(int(sys.argv[8]))
include_raw_droid = bool(int(sys.argv[9]))
extra_paths = [x.strip().strip("/") for x in sys.argv[10].splitlines() if x.strip()]

plan = json.loads(plan_path.read_text(encoding="utf-8"))


def fmt_bytes(n: int) -> str:
    if n < 0:
        return "unknown"
    v = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if v < 1024.0 or unit == "TB":
            return f"{v:.1f} {unit}" if unit != "B" else f"{int(v)} B"
        v /= 1024.0
    return f"{n} B"


def local_status(rel: str) -> str:
    p = local_root / rel
    if not p.exists():
        return "MISSING locally"
    if p.is_file():
        return f"EXISTS locally ({fmt_bytes(p.stat().st_size)})"
    try:
        out = subprocess.check_output(["du", "-sb", str(p)], stderr=subprocess.DEVNULL, text=True)
        sz = int(out.strip().split()[0])
        return f"EXISTS locally ({fmt_bytes(sz)}; rsync skips unchanged)"
    except Exception:
        return "EXISTS locally (rsync skips unchanged)"


target_dirs = plan.get("target_dirs", [])
if not target_dirs:
    print("\nERROR: No remote exp_d directories matched target glob:", plan.get("target_glob"))
    print("Available remote exp_d/ directories:")
    for d in plan.get("all_remote_exp_d", []):
        print(f"  - exp_d/{d}")
    sys.exit(1)

# Build ordered transfer manifest: (category, sync_mode, rel_path, is_dir, remote_size)
# sync_mode: "target_full" | "code_only" | "full"
tasks = []
seen = set()


def add_task(cat: str, mode: str, rel: str, is_dir: bool, size_bytes: int):
    rel = rel.strip("/")
    key = (mode, rel)
    if key in seen:
        return
    # Avoid duplicating if already covered by full sync of same path
    if mode == "code_only" and ("target_full", rel) in seen:
        return
    seen.add(key)
    tasks.append((cat, mode, rel, is_dir, size_bytes))


# 1. Target exp_d/d13* (full code + ckpts + outputs)
for item in target_dirs:
    add_task("1_target_d13", "target_full", item["rel"], item["is_dir"], item["size_bytes"])

# 2. Transitive exp_d code dependencies (code-only, excluding outputs/)
for item in plan.get("transitive_exp_d_code", []):
    add_task("2_dep_code", "code_only", item["rel"], True, item["size_bytes"])

# 2b. Missing exp/<mod> code dirs (only if missing locally!)
for item in plan.get("referenced_exp_code", []):
    if not (local_root / item["rel"]).exists():
        add_task("2_dep_code", "code_only", item["rel"], True, item["size_bytes"])

# 2c. Imported dinov2/*.py files
for item in plan.get("referenced_dinov2_files", []):
    add_task("2_dep_code", "full", item["rel"], item["is_dir"], item["size_bytes"])

# 3. Cross-module checkpoints & auxiliary artifacts referenced by d13*
for item in plan.get("cross_module_artifacts", []):
    add_task("3_dep_ckpts", "full", item["rel"], item["is_dir"], item["size_bytes"])
for item in plan.get("aux_data", []):
    add_task("3_aux_data", "full", item["rel"], item["is_dir"], item["size_bytes"])

# 4. LIBERO caches & datasets
inv = plan.get("remote_inventory", {})
all_remote_caches = inv.get("caches", [])
all_remote_libero_caches = [c for c in all_remote_caches if "libero" in c["name"].lower()]
all_remote_droid_caches = [c for c in all_remote_caches if "droid" in c["name"].lower()]

ref_libero_rels = {x["rel"] for x in plan.get("libero_caches_referenced", [])}
ref_droid_rels = {x["rel"] for x in plan.get("droid_caches_referenced", [])}

if not skip_caches and not skip_libero:
    for item in plan.get("libero_caches_referenced", []):
        add_task("4_libero_cache", "full", item["rel"], item["is_dir"], item["size_bytes"])
    if not only_ref_libero:
        for c in all_remote_libero_caches:
            if c["rel"] not in ref_libero_rels:
                add_task("4_libero_cache", "full", c["rel"], c["is_dir"], c["size_bytes"])
    for item in plan.get("libero_datasets_referenced", []):
        add_task("4_libero_dataset", "full", item["rel"], item["is_dir"], item["size_bytes"])

# 5. Necessary DROID caches
unselected_droid_caches = []
if not skip_caches and not skip_droid:
    ref_droid_items = plan.get("droid_caches_referenced", [])
    for item in ref_droid_items:
        add_task("5_droid_cache", "full", item["rel"], item["is_dir"], item["size_bytes"])

    if all_droid_caches:
        for c in all_remote_droid_caches:
            if c["rel"] not in ref_droid_rels:
                add_task("5_droid_cache", "full", c["rel"], c["is_dir"], c["size_bytes"])
    elif not ref_droid_items and plan.get("mentions_droid_in_target", False):
        if len(all_remote_droid_caches) == 1:
            c = all_remote_droid_caches[0]
            add_task("5_droid_cache", "full", c["rel"], c["is_dir"], c["size_bytes"])
        else:
            unselected_droid_caches = all_remote_droid_caches
    else:
        unselected_droid_caches = [c for c in all_remote_droid_caches if c["rel"] not in ref_droid_rels]

# 6. Other explicitly referenced caches (e.g., unified / rlbench)
if not skip_caches:
    for item in plan.get("other_caches_referenced", []):
        add_task("6_other_cache", "full", item["rel"], item["is_dir"], item["size_bytes"])

# 7. Raw DROID datasets only if explicitly enabled
if include_raw_droid:
    for item in plan.get("raw_droid_datasets_referenced", []):
        add_task("7_raw_droid", "full", item["rel"], item["is_dir"], item["size_bytes"])

# 8. User --extra paths
for ep in extra_paths:
    add_task("8_extra", "full", ep, True, -1)

# Print human-readable plan
print("\n======================== SYNC PLAN SUMMARY ========================")
total_remote = 0
for idx, (cat, mode, rel, is_dir, sz) in enumerate(tasks, 1):
    if sz > 0:
        total_remote += sz
    kind = "dir " if is_dir else "file"
    tag = f"{cat} ({mode})"
    print(f" {idx:2d}. [{tag:26s}] {kind} {rel}")
    print(f"     Remote: {fmt_bytes(sz):>10s} | Local: {local_status(rel)}")

print("-------------------------------------------------------------------")
print(f" Total items: {len(tasks)} | Sum of remote sizes (before skipping unchanged): {fmt_bytes(total_remote)}")
print(f" Saved full discovery JSON to: {plan_path}")

# Show remote caches & libero datasets NOT in plan for full visibility
selected_rels = {t[2] for t in tasks}
other_remote_caches = [c for c in all_remote_caches if c["rel"] not in selected_rels]
if other_remote_caches:
    print("\n[INFO] Other directories in remote caches/ NOT selected automatically:")
    for c in other_remote_caches:
        print(f"  - {c['rel']}  ({fmt_bytes(c['size_bytes'])})  [use --extra {c['rel']} if needed]")

other_libero_ds = [d for d in inv.get("libero_datasets", []) if d["rel"] not in selected_rels]
empty_or_missing_libero = [
    d for d in other_libero_ds
    if (not (local_root / d["rel"]).exists() or d["size_bytes"] > 1024 * 1024 and not any((local_root / d["rel"]).iterdir()))
]
if empty_or_missing_libero:
    print("\n[INFO] Remote bpp/datasets/libero/ dirs missing/empty locally (not referenced by d13*):")
    for d in empty_or_missing_libero:
        print(f"  - {d['rel']}  ({fmt_bytes(d['size_bytes'])})  [use --extra {d['rel']} if needed]")

if unselected_droid_caches and not ref_droid_rels and plan.get("mentions_droid_in_target", False):
    print("\n[WARN] d13* mentions 'droid', and multiple DROID caches exist on remote without an exact name match.")
    print("       Re-run with --extra caches/<name> or --all-droid-caches to pull the one you need:")
    for c in unselected_droid_caches:
        print(f"  - {c['rel']}  ({fmt_bytes(c['size_bytes'])})")

raw_droid = plan.get("raw_droid_datasets_referenced", [])
if raw_droid and not include_raw_droid:
    print("\n[INFO] Raw DROID dataset referenced but skipped by default (pass --include-raw-droid to pull):")
    for r in raw_droid:
        print(f"  - {r['rel']}  ({fmt_bytes(r['size_bytes'])})")

ext_paths = plan.get("external_paths", [])
if ext_paths:
    print("\n[WARN] External paths OUTSIDE remote repo root referenced by d13*:")
    for e in ext_paths:
        print(f"  - {e['abs']}  ({fmt_bytes(e['size_bytes'])})")

print("===================================================================\n")

# Write TSV manifest for bash rsync loop
with manifest_tsv.open("w", encoding="utf-8") as f:
    for cat, mode, rel, is_dir, sz in tasks:
        f.write(f"{cat}\t{mode}\t{rel}\t{1 if is_dir else 0}\t{sz}\n")
PY_LOCAL

if (( MODE_PLAN )); then
  echo "[PLAN ONLY] No files were copied. Run without --plan to execute rsync."
  exit 0
fi

RSYNC_COMMON=(
  -aH
  --info=progress2
  --human-readable
  --partial
  --partial-dir=.rsync-partial
  --timeout=120
)
if (( MODE_DRY_RUN )); then
  RSYNC_COMMON+=(--dry-run --itemize-changes)
fi
if (( SIZE_ONLY )); then
  RSYNC_COMMON+=(--size-only)
fi
if [[ "${RSYNC_BWLIMIT}" != "0" ]]; then
  RSYNC_COMMON+=("--bwlimit=${RSYNC_BWLIMIT}")
fi

run_rsync_retry() {
  local desc="$1"
  shift
  local attempt=1
  local rc=0
  while (( attempt <= MAX_RETRIES )); do
    open_ssh_master
    local rsh
    rsh="$(build_rsync_rsh)"
    if rsync -e "${rsh}" "${RSYNC_COMMON[@]}" "$@"; then
      return 0
    fi
    rc=$?
    # Exit code 24 = vanished source files (benign warning in active dirs)
    if (( rc == 24 )); then
      echo "[WARN] rsync reported vanished source files (exit 24) on ${desc}; continuing."
      return 0
    fi
    echo "[WARN] rsync failed (exit ${rc}) on ${desc} (attempt ${attempt}/${MAX_RETRIES}). Retrying in $((attempt * 5))s..." >&2
    sleep $((attempt * 5))
    attempt=$((attempt + 1))
  done
  echo "ERROR: rsync failed after ${MAX_RETRIES} attempts on ${desc} (last exit ${rc})." >&2
  return "${rc}"
}

echo "[4/4] Starting resumable rsync transfers..."
TOTAL_ITEMS="$(wc -l < "${MANIFEST_TSV}")"
IDX=0
FAILED_ITEMS=()

while IFS=$'\t' read -r cat mode rel is_dir sz; do
  IDX=$((IDX + 1))
  echo ""
  echo ">>> [${IDX}/${TOTAL_ITEMS}] [${cat}] ${rel}"
  T0="$(date +%s)"

  # For user --extra paths, verify type dynamically on remote
  if [[ "${cat}" == "8_extra" ]]; then
    remote_type="$(run_ssh "if [ -d '${REMOTE_ROOT}/${rel}' ]; then echo dir; elif [ -e '${REMOTE_ROOT}/${rel}' ]; then echo file; else echo missing; fi")"
    if [[ "${remote_type}" == "missing" ]]; then
      echo "ERROR: Extra path does not exist on remote: ${REMOTE_ROOT}/${rel}" >&2
      FAILED_ITEMS+=("${rel}")
      continue
    elif [[ "${remote_type}" == "file" ]]; then
      is_dir=0
    else
      is_dir=1
    fi
  fi

  RSYNC_ARGS=()
  if [[ "${is_dir}" == "1" ]]; then
    RSYNC_ARGS+=(--copy-unsafe-links)
    if [[ "${mode}" == "target_full" ]]; then
      RSYNC_ARGS+=(
        --exclude='__pycache__/'
        --exclude='*.pyc'
        --exclude='.*.lock'
        --exclude='.*.tmp*'
        --exclude='.rsync-partial/'
      )
      if (( SKIP_ROLLOUTS )); then
        RSYNC_ARGS+=(--exclude='layout_*/' --exclude='*.mp4')
      fi
    elif [[ "${mode}" == "code_only" ]]; then
      RSYNC_ARGS+=(
        --exclude='outputs/'
        --exclude='__pycache__/'
        --exclude='*.pyc'
        --exclude='*.pt'
        --exclude='*.pth'
        --exclude='*.ckpt'
        --exclude='*.safetensors'
        --exclude='*.npy'
        --exclude='*.npz'
        --exclude='*.mp4'
        --exclude='*.hdf5'
        --exclude='.*.lock'
        --exclude='.*.tmp*'
        --exclude='.rsync-partial/'
      )
    else
      RSYNC_ARGS+=(
        --exclude='.*.tmp*'
        --exclude='.*.lock'
        --exclude='.rsync-partial/'
      )
    fi

    if (( ! MODE_DRY_RUN )); then
      mkdir -p "${LOCAL_ROOT}/${rel}"
    fi
    if ! run_rsync_retry "${rel}" "${RSYNC_ARGS[@]}" \
        "${REMOTE_HOST}:${REMOTE_ROOT}/${rel}/" "${LOCAL_ROOT}/${rel}/"; then
      FAILED_ITEMS+=("${rel}")
      continue
    fi
  else
    # Single file: dereference symlink (-L) so we never pull a dangling remote symlink
    RSYNC_ARGS+=(-L)
    if (( ! MODE_DRY_RUN )); then
      mkdir -p "$(dirname "${LOCAL_ROOT}/${rel}")"
    fi
    if ! run_rsync_retry "${rel}" "${RSYNC_ARGS[@]}" \
        "${REMOTE_HOST}:${REMOTE_ROOT}/${rel}" "${LOCAL_ROOT}/${rel}"; then
      FAILED_ITEMS+=("${rel}")
      continue
    fi
  fi

  T1="$(date +%s)"
  echo "<<< Done [${IDX}/${TOTAL_ITEMS}] ${rel} ($((T1 - T0))s)"
done < "${MANIFEST_TSV}"

echo ""
echo "========================================================================"
if (( ${#FAILED_ITEMS[@]} > 0 )); then
  echo "FINISHED WITH ${#FAILED_ITEMS[@]} FAILED ITEM(S):"
  for f in "${FAILED_ITEMS[@]}"; do
    echo "  - ${f}"
  done
  echo "Re-run the script to resume only remaining/partial files."
  exit 1
fi

if (( MODE_DRY_RUN )); then
  echo "DRY-RUN COMPLETE. No local files were modified."
  exit 0
fi

echo "ALL ${TOTAL_ITEMS} ITEM(S) SYNCED SUCCESSFULLY!"

# Quick post-sync check for hardcoded remote root paths in newly synced exp_d/d13* code/scripts
shopt -s nullglob
SYNCED_TARGETS=("${LOCAL_ROOT}/exp_d"/${TARGET_GLOB})
shopt -u nullglob
if (( ${#SYNCED_TARGETS[@]} > 0 )); then
  HARDCODED_HITS="$(grep -rn "${REMOTE_ROOT}" "${SYNCED_TARGETS[@]}" \
    --include='*.py' --include='*.sh' --include='*.sbatch' --include='*.yaml' --include='*.yml' \
    2>/dev/null | head -n 20 || true)"
  if [[ -n "${HARDCODED_HITS}" ]]; then
    echo ""
    echo "[NOTE] Hardcoded '${REMOTE_ROOT}' paths found in synced code/scripts (review before running locally):"
    echo "${HARDCODED_HITS}"
  fi
fi
echo "========================================================================"
