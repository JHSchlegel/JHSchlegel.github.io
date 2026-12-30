"""Creates the three animations of the post: python animations.py [metropolis|annealing|genetic]

The genetic algorithm uses the functions defined in index.qmd.
"""

import math
import random
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

code = re.findall(r"```\{python\}\n(.*?)```", Path("index.qmd").read_text(), re.S)
post = {}
exec(code[0], post)
for cell in code:
    if "def clean_up" in cell or "def crossover" in cell:
        exec(cell, post)
cities, D, n, gap, length = (post[k] for k in ("cities", "D", "n", "gap", "length"))
BLUE, RED, INK, GREY = (post[k] for k in ("BLUE", "RED", "INK", "GREY"))
FRAMES, FPS = 240, 20


def edges(tour):
    return {frozenset(e) for e in zip(tour, tour[1:] + tour[:1])}


def anneal(steps, T_start, T_end, power, seed=1):
    """Annealing with reversals. Returns (step, temperature, route) for every frame."""
    marks = {int(steps * (k / FRAMES) ** power) for k in range(FRAMES)} | {steps}
    rng = random.Random(seed)
    tour = list(range(n))
    rng.shuffle(tour)
    T, cooling, frames = T_start, (T_end / T_start) ** (1 / steps), []
    for step in range(steps + 1):
        if step in marks:
            frames.append((step, T, tour[:]))
        i, j = sorted((int(rng.random() * n), int(rng.random() * n)))
        a, b, c, d = tour[i - 1], tour[i], tour[j], tour[(j + 1) % n]
        if a != c:
            delta = D[a][c] + D[b][d] - D[a][b] - D[c][d]
            if delta <= 0 or rng.random() < math.exp(-delta / T):
                tour[i:j + 1] = tour[i:j + 1][::-1]
        T *= cooling
    return frames


def evolve(children, size=30, seed=1):
    """The genetic algorithm. Returns (round, best route, all lengths) for every frame."""
    marks = {int(children * (k / FRAMES) ** 2) for k in range(FRAMES + 1)}
    rng, near = random.Random(seed), post["near"]
    population = []
    for _ in range(size):
        tour = post["clean_up"](rng.sample(range(n), n), D, near, range(n))
        population.append((length(tour, D), tour))
    frames = []
    for step in range(children + 1):
        if step in marks:
            frames.append((step, min(population)[1], [p[0] for p in population]))
        a, b = rng.sample(range(size), 2)
        p1, p2 = population[a][1], population[b][1]
        child = post["crossover"](p1, p2, rng)
        child = post["clean_up"](child, D, near, post["new_cities"](child, p1, p2))
        new = length(child, D)
        worse = max(a, b, key=lambda k: population[k][0])
        if new < population[worse][0] and all(new != old for old, _ in population):
            population[worse] = (new, child)
    return frames


def canvas():
    fig, (ax, side) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=128,
                                   gridspec_kw={"width_ratios": [1.75, 1]})
    fig.subplots_adjust(left=0.01, right=0.98, bottom=0.14, top=0.9, wspace=0.17)
    ax.scatter(*cities.T, s=4, color=INK, lw=0, zorder=3)
    route = LineCollection([], linewidths=1.1)
    ax.add_collection(route)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax, side, route


def write(name, fig, draw, count, hold=50):
    """Pipe the frames to ffmpeg and hold the last one for a while."""
    w, h = fig.canvas.get_width_height()
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
         "-r", str(FPS), "-i", "-", "-c:v", "libvpx-vp9", "-crf", "34", "-b:v", "0", "-row-mt", "1",
         "-cpu-used", "4", "-pix_fmt", "yuv420p", f"{name}.webm"], stdin=subprocess.PIPE)
    for k in range(count):
        draw(k)
        fig.canvas.draw()
        frame = bytes(fig.canvas.buffer_rgba())
        for _ in range(hold if k == count - 1 else 1):
            ffmpeg.stdin.write(frame)
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0


def metropolis():
    frames = anneal(1_000_000, 30, 30, power=3)
    steps = np.array([f[0] for f in frames]) / 1e6
    gaps = np.array([gap(length(f[2], D)) for f in frames])
    fig, ax, side, route = canvas()
    route.set_color(RED)
    side.set(xlabel="steps (millions)", yscale="log", xlim=(0, 1), ylim=(20, 2500), title="gap to the shortest route")
    side.set_yticks([30, 100, 300, 1000], ["30%", "100%", "300%", "1000%"])
    side.minorticks_off()
    line, = side.plot([], [], color=RED, lw=1.6)

    def draw(k):
        route.set_segments(cities[list(map(tuple, edges(frames[k][2])))])
        line.set_data(steps[:k + 1], gaps[:k + 1])
        ax.set_title(f"$T = 30$, gap {gaps[k]:,.0f}%")

    write("metropolis", fig, draw, len(frames))


def annealing():
    frames = anneal(3_000_000, 100, 3, power=1.5)
    steps, T = np.array([f[0] for f in frames]) / 1e6, np.array([f[1] for f in frames])
    gaps = [gap(length(f[2], D)) for f in frames]
    fig, ax, side, route = canvas()
    route.set_color(BLUE)
    fig.subplots_adjust(right=0.92, wspace=0.12)
    side.set(xlabel="steps (millions)", xlim=(0, 3), ylim=(0, 105))
    side.set_title("temperature", color=RED, loc="left")
    side.tick_params(axis="y", colors=RED)
    loss = side.twinx()
    loss.spines["right"].set_visible(True)
    loss.set(yscale="log", ylim=(3, 2500))
    loss.set_title("gap to shortest", color=BLUE, loc="right")
    loss.set_yticks([10, 100, 1000], ["10%", "100%", "1000%"])
    loss.minorticks_off()
    loss.tick_params(axis="y", colors=BLUE)
    curves = [(side.plot([], [], color=RED, lw=1.8)[0], side.plot([], [], "o", color=RED, ms=6, clip_on=False)[0], T),
              (loss.plot([], [], color=BLUE, lw=1.8)[0], loss.plot([], [], "o", color=BLUE, ms=6, clip_on=False)[0], gaps)]

    def draw(k):
        route.set_segments(cities[list(map(tuple, edges(frames[k][2])))])
        for line, dot, values in curves:
            line.set_data(steps[:k + 1], values[:k + 1])
            dot.set_data([steps[k]], [values[k]])
        ax.set_title(f"$T = {T[k]:.0f}$, gap {gaps[k]:,.0f}%")

    write("annealing", fig, draw, len(frames))


def genetic():
    frames = evolve(6000)
    final = edges(frames[-1][1])
    fig, ax, side, route = canvas()
    side.set(xlabel="children", yscale="log", xlim=(0, 6000), ylim=(0.2, 40), title="gap to the shortest route")
    side.set_yticks([0.3, 1, 3, 10, 30], ["0.3%", "1%", "3%", "10%", "30%"])
    side.minorticks_off()
    x = [f[0] for f in frames]
    best = [gap(min(f[2])) for f in frames]
    mean = [gap(np.mean(f[2])) for f in frames]
    l_mean, = side.plot([], [], color=GREY, lw=1.8, label="population average")
    l_best, = side.plot([], [], color=BLUE, lw=1.8, label="best route")
    side.legend(loc="upper right")

    def draw(k):
        now = sorted(edges(frames[k][1]), key=lambda e: e not in final)
        route.set_segments(cities[list(map(tuple, now))])
        route.set_color([BLUE if e in final else RED for e in now])
        l_mean.set_data(x[:k + 1], mean[:k + 1])
        l_best.set_data(x[:k + 1], best[:k + 1])
        ax.set_title(f"best route after {x[k]:,} children, gap {best[k]:.1f}%")

    write("genetic", fig, draw, len(frames))


if __name__ == "__main__":
    for name in sys.argv[1:] or ("metropolis", "annealing", "genetic"):
        globals()[name]()
