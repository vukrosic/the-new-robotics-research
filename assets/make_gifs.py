"""Draw one GIF per environment, played by the scripted policy, plus one still grid.

    python assets/make_gifs.py        # writes assets/<env>.gif and assets/envs.png

Pure PIL, runs in a few seconds on a CPU.
"""
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from envs import ENVS  # noqa: E402
from harnesses.scripted import POLICIES  # noqa: E402

S = 360          # canvas size in pixels
PAPER = (244, 242, 237)
INK = (21, 21, 21)
MUTED = (150, 146, 138)
RULE = (216, 212, 203)
ACCENT = (200, 64, 42)
GREEN = (60, 150, 100)
SEEDS = {"push": 3, "moving_target": 1, "peg_slot": 2, "catch_ball": 4,
         "balance_pole": 0, "hidden_goal": 5, "shell_game": 1}
TITLES = {"push": "push", "moving_target": "moving_target", "peg_slot": "peg_slot",
          "catch_ball": "catch_ball", "balance_pole": "balance_pole",
          "hidden_goal": "hidden_goal", "shell_game": "shell_game"}


def font(size):
    for f in ["/System/Library/Fonts/Menlo.ttc", "/Library/Fonts/Arial.ttf"]:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


F = font(15)


def P(x, y):
    """World [0,1]^2 (y up) to pixels, with a margin for the title."""
    m, top = 20, 40
    w = S - 2 * m
    return (m + x * w, top + (1 - y) * (S - top - m))


def R(r):
    return r * (S - 40)


def disc(d, x, y, r, fill=None, outline=None, width=3):
    cx, cy = P(x, y)
    pr = R(r)
    d.ellipse([cx - pr, cy - pr, cx + pr, cy + pr], fill=fill, outline=outline, width=width)


def frame(env, title, info):
    im = Image.new("RGB", (S, S), PAPER)
    d = ImageDraw.Draw(im)
    x0, y0 = P(0, 1)
    x1, y1 = P(1, 0)
    d.rectangle([x0, y0, x1, y1], outline=RULE, width=2)
    d.text((20, 12), title, font=F, fill=INK)
    d.text((S - 20, 12), info, font=F, fill=MUTED, anchor="ra")
    draw = globals()["draw_" + env.name]
    draw(d, env)
    return im


def draw_push(d, e):
    for g in e.goals:
        disc(d, g[0], g[1], e.goal_radius, outline=GREEN, width=3)
    for b in e.blocks:
        disc(d, b[0], b[1], e.block_radius, fill=INK)
    disc(d, e.robot[0], e.robot[1], e.robot_radius, fill=ACCENT)


def draw_moving_target(d, e):
    t = min(e.t, len(e.path) - 1)
    tail = e.path[max(0, t - 40): t + 1]
    pts = [P(p[0], p[1]) for p in tail]
    if len(pts) > 1:
        d.line(pts, fill=RULE, width=3)
    p = e.path[t]
    disc(d, p[0], p[1], e.track_radius, outline=GREEN, width=2)
    disc(d, p[0], p[1], 0.018, fill=INK)
    disc(d, e.robot[0], e.robot[1], 0.025, fill=ACCENT)


def draw_peg_slot(d, e):
    lo, hi = e.slot_y - e.gap / 2, e.slot_y + e.gap / 2
    for a, b in [(0, lo), (hi, 1)]:
        xa, ya = P(e.wall_x0, b)
        xb, yb = P(e.wall_x1, a)
        d.rectangle([xa, ya, xb, yb], fill=INK)
    disc(d, e.goal[0], e.goal[1], e.goal_radius, outline=GREEN, width=3)
    disc(d, e.peg[0], e.peg[1], e.peg_radius, fill=MUTED if e.jammed else ACCENT)


def draw_catch_ball(d, e):
    xa, ya = P(0, e.robot_y_max)
    xb, yb = P(1, 0)
    d.rectangle([xa, ya, xb, yb], fill=(236, 233, 226))
    t = min(e.t, len(e.pos) - 1)
    pts = [P(p[0], max(p[1], 0)) for p in e.pos[max(0, t - 30): t + 1]]
    if len(pts) > 1:
        d.line(pts, fill=RULE, width=3)
    b = e.pos[t]
    disc(d, b[0], max(b[1], 0), 0.02, fill=INK)
    disc(d, e.robot[0], e.robot[1], 0.03, fill=ACCENT)


def draw_balance_pole(d, e):
    x, _, th, _ = e.state
    cx = 0.5 + x / 6.0          # track |x| <= 2.4 maps into [0.1, 0.9]
    gy = 0.25
    d.line([P(0.08, gy), P(0.92, gy)], fill=RULE, width=3)
    xa, ya = P(cx - 0.08, gy + 0.06)
    xb, yb = P(cx + 0.08, gy)
    d.rectangle([xa, ya, xb, yb], fill=INK)
    L = 0.55
    top = (cx + L * math.sin(th), gy + 0.06 + L * math.cos(th))
    d.line([P(cx, gy + 0.06), P(*top)], fill=ACCENT, width=8)
    disc(d, top[0], top[1], 0.02, fill=ACCENT)


def draw_hidden_goal(d, e):
    vis = math.dist(e.goal, e.robot) <= e.view_radius
    disc(d, e.robot[0], e.robot[1], e.view_radius, fill=(236, 233, 226))
    if vis:
        disc(d, e.goal[0], e.goal[1], 0.03, fill=GREEN)
    else:
        disc(d, e.goal[0], e.goal[1], 0.03, outline=RULE, width=2)
    disc(d, e.robot[0], e.robot[1], 0.025, fill=ACCENT)


def draw_shell_game(d, e):
    ph = e._phase()
    for i, x in enumerate(e.cups_x):
        cx, cy = P(x, e.cup_y)
        w, h = 30, 34
        d.polygon([(cx - w * 0.7, cy + h / 2), (cx + w * 0.7, cy + h / 2),
                   (cx + w / 2, cy - h / 2), (cx - w / 2, cy - h / 2)],
                  fill=INK if not (ph == 0 and i == e.answer) else ACCENT)
        if e.touched == i:
            d.text((cx, cy + 30), "picked", font=F, fill=GREEN if i == e.answer else ACCENT, anchor="ma")
    label = ["cue: remember the red cup", "wait: cue hidden", "go: touch the cup"][ph]
    d.text((S / 2, S - 70), label, font=F, fill=MUTED, anchor="ma")
    disc(d, e.robot[0], e.robot[1], 0.025, fill=ACCENT)


def run(name):
    env = ENVS[name]()
    policy = POLICIES[name]
    obs = env.reset(SEEDS[name])
    frames = [frame(env, TITLES[name], "step 0")]
    done = False
    while not done:
        obs, done, info = env.step(policy(obs))
        if env.t % 2 == 0 or done:
            frames.append(frame(env, TITLES[name], f"step {env.t}"))
    tag = "success" if env.success() else "fail"
    end = frame(env, TITLES[name], tag)
    frames += [end] * 15
    out = os.path.join(ROOT, "assets", f"{name}.gif")
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=32) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=50, loop=0, optimize=True)
    return frames[len(frames) // 2 - 8], tag


def main():
    stills = []
    for name in ENVS:
        im, tag = run(name)
        stills.append(im)
        print(f"{name}: {tag}, {os.path.getsize(os.path.join(ROOT, 'assets', name + '.gif')) // 1024} KB")
    cols = 4
    rows = math.ceil(len(stills) / cols)
    grid = Image.new("RGB", (cols * S, rows * S), PAPER)
    for i, im in enumerate(stills):
        grid.paste(im, ((i % cols) * S, (i // cols) * S))
    grid.save(os.path.join(ROOT, "assets", "envs.png"))


if __name__ == "__main__":
    main()
