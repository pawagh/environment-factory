"""The 90-second demo: python demo.py

Split panel — left: the live environment; right: the LLM policy's reasoning
scratchpad, the objective checklist flipping live, and tick/action/reward.
A text box at the bottom mutates the world while you watch:

    make it harder            add a patrolling enemy      make it easier
    flood it with hazard      add a gem                   more cover
    <anything else>           -> full LLM regeneration (needs API key)

Every edit is re-validated (A* solvability) before it replaces the world;
rejected edits report why and leave the current world running.

Works without an API key: the policy falls back to the scripted A* oracle
and refinement falls back to keyword mutations — the demo never crashes.

    python demo.py --policy scripted     # skip the LLM even with a key
    python demo.py --prompt "two locked doors guard the goal"
    python demo.py --capture out.gif     # headless: record the demo panel
"""

from __future__ import annotations

import argparse
import os
import queue
import threading
import time

import numpy as np

from harness import load_dotenv

load_dotenv()  # so `cp .env.example .env` + editing the key just works

from engine import physics
from engine.objectives import ObjectiveTracker
from engine.renderer import render_ascii, render_pygame, render_rgb
from generator.pipeline import GenerationPipeline
from generator.spec import EnvironmentSpec
from generator.validator import validate
from generator.variation import apply_named_mutation, mutate

SIZE = (1280, 720)
PANEL_X = 720                # right panel starts here
BG = (16, 17, 22)
PANEL_BG = (24, 26, 33)
TEXT = (208, 210, 220)
DIM = (130, 133, 148)
ACCENT = (80, 170, 255)
OK = (80, 200, 120)
BAD = (230, 90, 80)
DEFAULT_PROMPT = "arena with cover and a patrolling enemy guarding a gem"


# ----------------------------------------------------------------- state ----

class Session:
    """One live environment + policy episode, mutable via refinement."""

    def __init__(self, prompt: str, policy_name: str,
                 cache_dir: str = "examples", model: str | None = None):
        self.pipeline = GenerationPipeline(cache_dir=cache_dir)
        self.policy_name = policy_name
        self.model = model
        self.status = ""
        self.spec, report = self.pipeline.generate(prompt)
        if report.source == "procedural_fallback":
            self.status = "LLM unavailable -> procedural generator"
        self.policy = self._make_policy(policy_name)
        self.reset_episode()

    def _make_policy(self, name: str):
        if name == "llm" and os.environ.get("ANTHROPIC_API_KEY"):
            from policy.llm_policy import LLMPolicy
            return LLMPolicy(**({"model": self.model} if self.model else {}))
        if name == "llm":
            self.status = "no ANTHROPIC_API_KEY -> scripted A* oracle"
        from policy.scripted import ScriptedPolicy
        return ScriptedPolicy()

    def reset_episode(self) -> None:
        self.world = self.spec.build_world()
        self.objectives = self.spec.build_objectives()
        self.tracker = ObjectiveTracker(self.objectives)
        self.tracker.update(self.world.snapshot())
        self.policy.reset()
        self.last_action = None
        self.done = False
        self.done_at = 0.0

    # ------------------------------------------------------ episode step ----

    def compute_action(self):
        """Runs on the worker thread (LLM latency must not block the UI)."""
        progress = self.tracker.progress()
        info = {
            "world": self.world,
            "ascii": render_ascii(self.world),
            "tick": self.world.tick,
            "player": self.world.player.to_dict() if self.world.player else None,
            "objectives": [{"id": o.id, "description": o.description,
                            "done": progress[o.id]} for o in self.objectives],
        }
        return self.policy.act(render_rgb(self.world), info)

    def apply_action(self, action) -> None:
        self.last_action = action
        physics.step(self.world, action)
        self.tracker.update(self.world.snapshot())
        if (self.tracker.is_terminal() or self.tracker.is_complete()
                or self.world.tick >= 200):
            self.done = True
            self.done_at = time.time()

    # -------------------------------------------------------- refinement ----

    def refine(self, text: str) -> None:
        """Mutate or regenerate the current spec; only a validated result
        replaces the world."""
        text_l = text.lower()
        op = _parse_refinement(text_l)
        if op is not None:
            kind, arg = op
            for attempt in range(6):
                seed = (hash(text) + attempt * 7919) & 0x7FFFFFFF
                cand = (mutate(self.spec, seed, arg) if kind == "difficulty"
                        else apply_named_mutation(self.spec, arg, seed))
                result = validate(cand)
                if result.ok:
                    self.spec = cand
                    self.reset_episode()
                    self.status = (f"applied: {arg if kind != 'difficulty' else kind} "
                                   f"(oracle solves in {result.solve_ticks} ticks)")
                    return
            self.status = f"rejected: {result.summary()[:80]}"
            return
        # free text -> full regeneration (LLM if available, fallback otherwise)
        spec, report = self.pipeline.generate(text, seed=self.world.seed + 1)
        self.spec = spec
        self.reset_episode()
        self.status = f"new environment ({report.source})"


def _parse_refinement(text: str):
    if "harder" in text:
        return ("difficulty", 0.2)
    if "easier" in text:
        return ("difficulty", -0.2)
    remove = any(w in text for w in ("remove", "fewer", "less", "delete", "drain"))
    for keywords, op in [
        (("enemy", "enemies", "patrol", "turret", "guard"), "enemy"),
        (("hazard", "lava", "acid", "flood"), "hazard"),
        (("gem", "pickup", "coin", "loot", "item"), "pickup"),
        (("cover", "wall", "obstacle"), "add_cover"),
        (("faster", "speed up",), "speed_up"),
        (("slower", "slow",), "slow_down"),
    ]:
        if any(k in text for k in keywords):
            if op in ("add_cover", "speed_up", "slow_down"):
                return ("named", op)
            return ("named", f"{'remove' if remove else 'add'}_{op}")
    return None


# -------------------------------------------------------------- rendering ----

def build_frame(pygame, screen, session: Session, fonts, input_text: str) -> None:
    font, small, big = fonts
    screen.fill(BG)

    # left: the environment
    env_rect = pygame.Rect(10, 10, PANEL_X - 20, SIZE[1] - 20)
    env_surface = screen.subsurface(env_rect)
    render_pygame(session.world, env_surface)

    x = PANEL_X + 14
    w = SIZE[0] - x - 14

    # reasoning scratchpad
    y = 18
    screen.blit(big.render("policy reasoning", True, ACCENT), (x, y))
    y += 30
    scratch = getattr(session.policy, "scratchpad", None)
    if scratch:
        lines: list[str] = []
        for entry in scratch[-6:]:
            lines.extend(_wrap(entry or "…", 58))
        for line in lines[-13:]:
            screen.blit(small.render(line, True, TEXT), (x, y))
            y += 18
    else:
        screen.blit(small.render("scripted A* oracle — plans with full state,",
                                 True, DIM), (x, y))
        screen.blit(small.render("no scratchpad. Run with an API key for the "
                                 "LLM policy.", True, DIM), (x, y + 18))
        y += 36
    y = max(y, 290)

    # objectives checklist
    screen.blit(big.render("objectives", True, ACCENT), (x, y))
    y += 30
    progress = session.tracker.progress()
    for obj in session.objectives:
        done = progress[obj.id]
        mark = "[x]" if done else "[ ]"
        color = OK if done else TEXT
        for i, line in enumerate(_wrap(f"{mark} {obj.description}", 56)):
            screen.blit(font.render(line, True, color), (x, y))
            y += 20
    y += 12

    # status line
    screen.blit(big.render("state", True, ACCENT), (x, y))
    y += 30
    action = session.last_action
    action_text = "—"
    if action is not None:
        parts = [n for n, v in (("fwd", action.forward), ("back", action.backward),
                                ("left", action.left), ("right", action.right)) if v]
        if action.mouse_dx:
            parts.append(f"turn {action.mouse_dx:+.2f}")
        action_text = " + ".join(parts) or "noop"
    rows = [
        f"tick    {session.world.tick}",
        f"action  {action_text}",
        f"reward  {session.tracker.total_reward():.1f}",
        f"env     {session.spec.name} ({session.spec.metadata.get('source')})",
    ]
    for row in rows:
        screen.blit(font.render(row, True, TEXT), (x, y))
        y += 22

    if session.done:
        ok = session.tracker.is_complete()
        banner = "SUCCESS — all objectives met" if ok else "EPISODE OVER"
        screen.blit(big.render(banner, True, OK if ok else BAD), (x, y + 6))
        y += 34

    if session.status:
        for line in _wrap(session.status, 58):
            screen.blit(small.render(line, True, DIM), (x, y + 4))
            y += 18

    # input box
    box = pygame.Rect(x, SIZE[1] - 54, w, 34)
    pygame.draw.rect(screen, PANEL_BG, box, border_radius=4)
    pygame.draw.rect(screen, DIM, box, width=1, border_radius=4)
    prompt_text = input_text or "type to reshape the world — e.g. \"make it harder\""
    color = TEXT if input_text else DIM
    screen.blit(font.render(prompt_text[-62:], True, color), (box.x + 8, box.y + 8))


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for word in words:
        if len(cur) + len(word) + 1 > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    return lines or [""]


# ------------------------------------------------------------------ live ----

def run_live(args) -> None:
    import pygame
    pygame.init()
    screen = pygame.display.set_mode(SIZE)
    pygame.display.set_caption("environment factory — live demo")
    fonts = (_font(pygame, 15), _font(pygame, 13), _font(pygame, 17))
    clock = pygame.time.Clock()

    session = Session(args.prompt, args.policy, model=args.model)
    actions: queue.Queue = queue.Queue(maxsize=1)
    want_action = threading.Event()
    stop = threading.Event()

    def worker():
        while not stop.is_set():
            if not want_action.wait(timeout=0.1):
                continue
            want_action.clear()
            try:
                actions.put(session.compute_action())
            except Exception as exc:   # the demo never crashes
                session.status = f"policy error: {exc}"

    threading.Thread(target=worker, daemon=True).start()
    want_action.set()
    input_text = ""
    tick_interval = 1 / 20 if args.policy == "scripted" or \
        not os.environ.get("ANTHROPIC_API_KEY") else 0.0
    last_step = 0.0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_RETURN and input_text.strip():
                    session.status = "working..."
                    build_frame(pygame, screen, session, fonts, "")
                    pygame.display.flip()
                    session.refine(input_text.strip())
                    input_text = ""
                    with actions.mutex:
                        actions.queue.clear()
                    want_action.set()
                elif event.key == pygame.K_BACKSPACE:
                    input_text = input_text[:-1]
                elif event.unicode and event.unicode.isprintable():
                    input_text += event.unicode

        if not session.done:
            try:
                action = actions.get_nowait()
                now = time.time()
                if now - last_step >= tick_interval:
                    session.apply_action(action)
                    last_step = now
                    if not session.done:
                        want_action.set()
                else:
                    actions.put(action)  # pace scripted play to real time
            except queue.Empty:
                pass
        elif time.time() - session.done_at > 3.0:
            session.reset_episode()
            want_action.set()

        build_frame(pygame, screen, session, fonts, input_text)
        pygame.display.flip()
        clock.tick(60)

    stop.set()
    pygame.quit()


def _font(pygame, size: int):
    for name in ("menlo", "monaco", "dejavusansmono", "consolas"):
        try:
            f = pygame.font.SysFont(name, size)
            if f is not None:
                return f
        except Exception:
            continue
    return pygame.font.Font(None, size + 2)


# --------------------------------------------------------------- capture ----

def run_capture(args) -> None:
    """Headless: record the composed demo panel to a GIF (for the README)."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from PIL import Image
    pygame.init()
    pygame.display.set_mode((64, 64))     # dummy driver needs a display init
    screen = pygame.Surface(SIZE)
    fonts = (_font(pygame, 15), _font(pygame, 13), _font(pygame, 17))

    session = Session(args.prompt, args.policy, model=args.model)
    frames: list[Image.Image] = []
    refinements = {40: "make it harder", 110: "add a patrolling enemy"}
    step = 0
    while step < args.capture_ticks and len(frames) < 600:
        if session.done:
            session.reset_episode()
        if step in refinements:
            session.status = f'> {refinements[step]}'
            session.refine(refinements[step])
        session.apply_action(session.compute_action())
        build_frame(pygame, screen, session, fonts,
                    refinements.get(step, ""))
        raw = pygame.image.tostring(screen, "RGB")
        img = Image.frombytes("RGB", SIZE, raw)
        frames.append(img.resize((SIZE[0] // 2, SIZE[1] // 2)))
        step += 1

    frames[0].save(args.capture, save_all=True, append_images=frames[1:],
                   duration=70, loop=0)
    print(f"wrote {args.capture} ({len(frames)} frames)")
    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--policy", default="llm", choices=["llm", "scripted"])
    parser.add_argument("--model", default=None,
                        help="LLM policy model override (default claude-sonnet-4-6)")
    parser.add_argument("--capture", default=None,
                        help="record the demo panel to this GIF, headless")
    parser.add_argument("--capture-ticks", type=int, default=180)
    args = parser.parse_args()
    if args.capture:
        run_capture(args)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
