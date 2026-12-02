#!/usr/bin/env bash
# Shared helpers for benchmarks/*/get.sh. Source it; do not run it.
# Rules: no sudo, ask before any download over 1 GB, never install anything system-wide.

DEST_ROOT="${BENCH_HOME:-$HOME/robot-benchmarks}"

say()  { printf '%s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }

# confirm "question" -> returns 0 only on y/yes typed at a terminal.
confirm() {
  local ans=""
  if [ ! -t 0 ]; then warn "not a terminal, answering no: $1"; return 1; fi
  read -r -p "$1 [y/N] " ans || true
  case "$ans" in y|Y|yes|YES) return 0 ;; *) return 1 ;; esac
}

# check_gpu MIN_GB REQUIRED(yes|no)
check_gpu() {
  local min_gb="$1" required="$2"
  if command -v nvidia-smi >/dev/null 2>&1; then
    local mib
    mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | tail -1 | tr -d ' ')
    say "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), $((mib / 1024)) GB"
    if [ "$min_gb" -gt 0 ] && [ "$((mib / 1024))" -lt "$min_gb" ]; then
      warn "this benchmark wants an NVIDIA GPU with ${min_gb} GB or more."
      [ "$required" = yes ] && { confirm "Continue anyway?" || exit 1; }
    fi
  else
    if [ "$required" = yes ]; then
      warn "no NVIDIA GPU found (nvidia-smi missing). This benchmark needs one (${min_gb} GB or more)."
      confirm "Continue anyway (clone only)?" || exit 1
    else
      say "GPU: none found. This benchmark can run on a CPU."
    fi
  fi
}

# check_disk NEED_GB
check_disk() {
  local need="$1" free_gb
  mkdir -p "$DEST_ROOT"
  free_gb=$(df -Pk "$DEST_ROOT" | awk 'NR==2 {print int($4 / 1048576)}')
  say "Disk: ${free_gb} GB free under $DEST_ROOT (setup wants about ${need} GB)."
  if [ "$free_gb" -lt "$need" ]; then
    warn "not enough free disk for the full setup."
    confirm "Continue with the clone only?" || exit 1
  fi
}

# repo_size_gb OWNER/REPO -> prints the GitHub repo size in GB (or "unknown").
repo_size_gb() {
  local kb
  kb=$(curl -fsSL -m 15 "https://api.github.com/repos/$1" 2>/dev/null \
       | python3 -c 'import sys,json; print(json.load(sys.stdin).get("size",""))' 2>/dev/null || true)
  if [ -n "$kb" ]; then python3 -c "print(round($kb / 1048576, 2))"; else echo unknown; fi
}

# clone_pinned OWNER/REPO REF NAME [--submodules]
# REF is a tag or a 40-char commit. Shallow clone of that one ref only.
clone_pinned() {
  local repo="$1" ref="$2" name="$3" sub="${4:-}" dest size
  dest="$DEST_ROOT/$name"
  if [ -d "$dest/.git" ]; then say "Already cloned: $dest"; return 0; fi
  size=$(repo_size_gb "$repo")
  say "Repo https://github.com/$repo at $ref, size on GitHub: ${size} GB"
  if [ "$size" = unknown ] || python3 -c "import sys; sys.exit(0 if float('$size') > 1 else 1)"; then
    confirm "This clone may be over 1 GB. Clone it?" || { say "Skipped clone."; return 0; }
  fi
  mkdir -p "$dest"
  git -C "$dest" init -q
  git -C "$dest" remote add origin "https://github.com/$repo.git"
  git -C "$dest" fetch -q --depth 1 origin "$ref"
  git -C "$dest" checkout -q FETCH_HEAD
  if [ "$sub" = --submodules ]; then
    say "This repo uses git submodules."
    confirm "Fetch submodules too (size unknown)?" && git -C "$dest" submodule update --init --recursive --depth 1
  fi
  say "Cloned to $dest"
}
