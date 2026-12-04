"""Record one episode of a policy as a GIF: python -m speedruns.make_gif --task slide --policy <work dir> [--seed N].
Without --seed it uses the first eval seed the policy solves (or seed 1000 if none of the first 30)."""
import argparse
import os

import numpy as np
from PIL import Image

from speedruns.common import episode_success, load_policy, load_task

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def episode(task, pol, seed, render=False, every=1, camera=None):
    cam = {"camera_name": camera} if camera else {}
    env = task.make_env(render_mode="rgb_array", width=320, height=240, **cam) if render else task.make_env()
    if hasattr(pol, "reset"):
        pol.reset()
    obs, _ = env.reset(seed=seed)
    frames, done, k = [], False, 0
    while not done:
        obs, _, term, trunc, _ = env.step(np.asarray(pol.act(obs.copy()), dtype=float))
        done = term or trunc
        if render and k % every == 0:
            frames.append(Image.fromarray(env.render()))
        k += 1
    ok = episode_success(task, env, obs)
    env.close()
    return ok, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--every", type=int, default=1, help="keep every n-th frame")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (2 = twice real time)")
    ap.add_argument("--camera", help="MuJoCo camera name, e.g. track for ant")
    ap.add_argument("--out")
    a = ap.parse_args()
    task = load_task(a.task)
    pol = load_policy(a.policy)
    if hasattr(pol, "setup"):
        pol.setup(None)
    seed = a.seed
    if seed is None:
        seed = next((s for s in task.EVAL_SEEDS[:30] if episode(task, pol, s)[0]), task.EVAL_SEEDS[0])
    ok, frames = episode(task, pol, seed, render=True, every=a.every, camera=a.camera)
    method = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(a.policy))))
    out = a.out or os.path.join(ROOT, "speedruns", "gifs", f"{task.NAME}_{method}.gif")
    dt = (getattr(task, "DT", None) or task.make_env().unwrapped.dt) * a.every / a.speed
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 * dt), loop=0, optimize=True)
    kb = os.path.getsize(out) // 1024
    print(f"{out}: seed {seed}, success {ok}, {len(frames)} frames, {kb} KB")
    if kb > 800:  # keep the repo small: GIFs stay under 800 KB
        print(f"  over 800 KB: rerun with --every 2 (or 3) before committing")


if __name__ == "__main__":
    main()
