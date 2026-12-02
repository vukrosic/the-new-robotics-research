"""Download a baseline checkpoint listed in baselines/models.json.

  python baselines/get_model.py --list
  python baselines/get_model.py smolvla --dry-run
  python baselines/get_model.py octo-small

Only models.json entries with a hf_id can be downloaded. Downloads over 1 GB ask first.
Files go to the normal Hugging Face cache unless you pass --dir.
"""
import argparse
import json
import sys
from pathlib import Path

TABLE = Path(__file__).with_name("models.json")
ASK_ABOVE_GB = 1.0


def load():
    return {m["name"]: m for m in json.loads(TABLE.read_text())["models"]}


def show_list(models):
    print(f"{'name':28} {'group':15} {'params':22} {'hf_id':58} compute")
    for m in models.values():
        print(f"{m['name']:28} {m['group']:15} {str(m['params'])[:22]:22} "
              f"{str(m['hf_id'] or '-')[:58]:58} {m['compute']}")


def remote_size_gb(api, hf_id):
    """Sum of file sizes in the repo's main revision, or None if unknown."""
    info = api.model_info(hf_id, files_metadata=True)
    sizes = [s.size for s in (info.siblings or []) if s.size is not None]
    return sum(sizes) / 1e9 if sizes else None


def confirm(question):
    if not sys.stdin.isatty():
        print(f"Not a terminal, answering no: {question}")
        return False
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", nargs="?", help="a name from --list")
    p.add_argument("--list", action="store_true", help="print the table and exit")
    p.add_argument("--dry-run", action="store_true", help="show size and target, download nothing")
    p.add_argument("--dir", default=None, help="download into this folder instead of the HF cache")
    p.add_argument("--yes", action="store_true", help="skip the >1 GB question")
    a = p.parse_args()

    models = load()
    if a.list or not a.name:
        show_list(models)
        return
    if a.name not in models:
        sys.exit(f"unknown model {a.name!r}. Run --list.")
    m = models[a.name]
    if not m.get("hf_id"):
        sys.exit(f"{a.name} has no Hugging Face checkpoint. Code: {m['repo']}")

    print(f"{a.name}: {m['what']}")
    print(f"  hf_id {m['hf_id']}  params {m['params']}  license {m['license']}")
    print(f"  compute {m['compute']}")

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError:
        print("huggingface_hub is not installed. Run:  pip install -U huggingface_hub")
        return

    api = HfApi()
    try:
        size = remote_size_gb(api, m["hf_id"])
    except Exception as e:  # network error, gated repo, renamed repo
        sys.exit(f"could not read {m['hf_id']} on Hugging Face: {e}")
    size_txt = f"{size:.2f} GB" if size is not None else "unknown size"
    print(f"  download size {size_txt}")

    if a.dry_run:
        print(f"Dry run: would download {m['hf_id']} to {a.dir or 'the Hugging Face cache'}.")
        return
    if (size is None or size > ASK_ABOVE_GB) and not a.yes:
        if not confirm(f"Download {m['hf_id']} ({size_txt})?"):
            print("Cancelled.")
            return
    path = snapshot_download(repo_id=m["hf_id"], local_dir=a.dir)
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
