#!/usr/bin/env python3
"""iniesta CLI — interactive story terminal for the TinyTale checkpoint.

Run:
    ./cli.py
    ./cli.py --prompt "Once upon a time" --preset balanced --tokens 400
    ./cli.py --batch 5

Inside the REPL:
    weave [spark...]   start a new tale (asks for a spark if omitted)
    another            weave the same spark again with a fresh seed
    continue [tokens]  keep the current tale going
    spark [n|random]   list, choose, or pick a built-in spark
    preset [name]      list or apply a decoding mood
    settings           show every dial and the current tale
    set <dial> <value> change temperature/topk/topp/rp/tokens/seed/tidy/halt
    batch [n] [spark ...]  generate n variations and save them under stories/
    save [name]        save the current tale
    show [n]           show the current tale or history item n
    history            list past tales from this session
    ink [best|latest]  list checkpoint status or switch files
    status             checkpoint + engine status
    wake [best]        (re)load a checkpoint
    help               show commands
    quit               leave iniesta
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_ROOT))  # for `server`
sys.path.insert(0, str(REPO_ROOT))  # for repo helpers
os.chdir(REPO_ROOT)

from server.engine import CHECKPOINTS, ENGINE

PRESETS = {
    "focused": {
        "temperature": 0.6,
        "top_k": 20,
        "top_p": 0.90,
        "repetition_penalty": 1.15,
        "note": "steady hand, on-topic telling",
    },
    "balanced": {
        "temperature": 0.8,
        "top_k": 40,
        "top_p": 0.95,
        "repetition_penalty": 1.10,
        "note": "the recommended temper",
    },
    "dreamy": {
        "temperature": 1.0,
        "top_k": 60,
        "top_p": 0.97,
        "repetition_penalty": 1.05,
        "note": "soft, hazy, a little strange",
    },
    "chaotic": {
        "temperature": 1.3,
        "top_k": 100,
        "top_p": 0.99,
        "repetition_penalty": 1.00,
        "note": "wild weather ahead",
    },
    "greedy": {
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.00,
        "repetition_penalty": 1.00,
        "note": "always the likeliest next word",
    },
}

SPARKS = [
    "A fox who stole the moon's shadow",
    "The lighthouse keeper's cat",
    "A bakery that only opens at midnight",
    "A girl who could hear what trees remember",
    "The whale who swallowed a library",
    "A clockmaker whose clocks tell stories",
    "The last dragon in a town of gardeners",
    "A boy who traded his shadow for a map",
    "The librarian of the sunken ship",
    "A hedgehog postman delivering rainclouds",
    "The night train nobody remembers boarding",
    "A witch who repairs broken umbrellas",
    "The boy who befriended the north wind",
    "A lantern-lighter who grants one wish per flame",
]

STORY_DIR = APP_ROOT / "stories"

RESET = "\033[0m"


def color(text: str, code: str) -> str:
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return text
    return f"\033[{code}m{text}{RESET}"


def dim(text: str) -> str:
    return color(text, "90")


def accent(text: str) -> str:
    return color(text, "36")


def gold(text: str) -> str:
    return color(text, "33")


def ok(text: str) -> str:
    return color(text, "32")


def bad(text: str) -> str:
    return color(text, "31")


def slugify(text: str, max_parts: int = 7) -> str:
    words = [
        w
        for w in "".join(ch if ch.isalnum() else " " for ch in text.lower()).split()
        if w
    ]
    return "-".join(words[:max_parts]) or "untitled-tale"


def word_count(text: str) -> int:
    return len(text.split())


def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m {secs:02d}s"


def rule(char: str = "─", width: int = 58) -> str:
    return char * width


class StoryCLI:
    def __init__(self, checkpoint: str = "best") -> None:
        self.checkpoint = checkpoint
        self.apply_preset("balanced", silent=True)
        self.max_new_tokens = int(
            getattr(__import__("config"), "GENERATE_MAX_TOKENS", 600)
        )
        self.seed = int(getattr(__import__("config"), "SEED", 42))
        self.tidy_ending = True
        self.halt_phrase = ""
        self.story = ""
        self.last_prompt = ""
        self.history: list[dict] = []

    # ------------------------------------------------------------- engine
    def load(self, name: str, announce: bool = True) -> bool:
        if name not in CHECKPOINTS:
            print(bad(f"unknown ink {name!r} (choose best or latest)"))
            return False

        label = CHECKPOINTS[name]["label"]
        path = CHECKPOINTS[name]["path"]
        if not path.exists():
            print(bad(f"✗ {label} is missing from {path}"))
            if name == "latest":
                print(
                    dim(
                        "  only best.pt is currently present; copy the fresh 50k resume model.pt into the repo root to enable latest."
                    )
                )
            return False

        if announce:
            print(dim(f"· waking {label} …"))
        t0 = time.perf_counter()
        try:
            ENGINE.load(name)
            self.checkpoint = name
            info = ENGINE._meta.get(name, {})
            step = info.get("step")
            val = info.get("val_loss")
            params = info.get("params")
            bits = [f"{label} is awake"]
            if params:
                bits.append(f"{params / 1e6:.1f}M params")
            if step is not None:
                bits.append(f"step {step}")
            if val is not None:
                bits.append(f"val {val:.4f}")
            bits.append(format_seconds(time.perf_counter() - t0))
            print(ok("✓ " + " · ".join(bits)))
            return True
        except Exception as exc:
            print(bad(f"✗ could not wake {label}: {exc}"))
            if name == "latest":
                print(
                    dim(
                        "  the optional resume checkpoint does not match the current tokenizer; use `ink best`."
                    )
                )
            else:
                print(
                    dim("  check the file, tokenizer match, and checkpoint metadata.")
                )
            return False

    def checkpoint_info(self) -> str:
        status = ENGINE.status()
        info = status["checkpoints"].get(self.checkpoint, {})
        bits = [info.get("label", self.checkpoint)]
        if info.get("exists") is False:
            bits.append("missing")
        if info.get("step") is not None:
            bits.append(f"step {info['step']}")
        if info.get("val_loss") is not None:
            bits.append(f"val {info['val_loss']:.4f}")
        if info.get("params") is not None:
            bits.append(f"{info['params'] / 1e6:.1f}M params")
        return " · ".join(str(b) for b in bits if b)

    # ----------------------------------------------------------- generation
    def apply_preset(self, preset_id: str, silent: bool = False) -> bool:
        preset_id = preset_id.lower()
        preset = PRESETS.get(preset_id)
        if not preset:
            print(
                bad(f"unknown preset {preset_id!r}; choose from: {', '.join(PRESETS)}")
            )
            return False
        self.preset_id = preset_id
        self.temperature = preset["temperature"]
        self.top_k = preset["top_k"]
        self.top_p = preset["top_p"]
        self.repetition_penalty = preset["repetition_penalty"]
        if not silent:
            print(ok(f"preset {self.preset_id} — {preset['note']}"))
        return True

    def request(self, prompt: str, seed: int | None = None) -> dict:
        return {
            "prompt": prompt,
            "checkpoint": self.checkpoint,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "max_new_tokens": self.max_new_tokens,
            "seed": seed if seed is not None else self.seed,
            "tidy_ending": self.tidy_ending,
            "halt_phrase": self.halt_phrase,
            "continue_draft": False,
        }

    def generate(
        self,
        prompt: str,
        seed: int | None = None,
        show_prompt: bool = True,
        action: str = "weave",
    ):
        if ENGINE.resident != self.checkpoint and not self.load(self.checkpoint):
            return None

        seed = int(self.seed if seed is None else seed)
        label = CHECKPOINTS[self.checkpoint]["label"]
        status = ENGINE.status()
        info = status["checkpoints"].get(self.checkpoint, {})
        step = info.get("step")

        print()
        print(
            dim(
                f"  {action} · {label}"
                + (f" · step {step}" if step is not None else "")
                + f" · seed {seed} · {self.preset_id}"
            )
        )
        print(dim("  " + rule("─", 58)))
        print()
        if show_prompt:
            print(accent(prompt), end="", flush=True)

        try:
            for event in ENGINE.generate_stream(self.request(prompt, seed)):
                if event["type"] == "loading":
                    print(
                        dim(f"  loading {CHECKPOINTS[event['checkpoint']]['label']} …"),
                        flush=True,
                    )
                elif event["type"] == "begin":
                    pass
                elif event["type"] == "token":
                    print(event["delta"], end="", flush=True)
                elif event["type"] == "error":
                    print(bad(f"\n✗ {event['message']}"))
                    return None
                elif event["type"] == "done":
                    story = event["story"]
                    self.story = story
                    self.last_prompt = prompt if action == "weave" else self.last_prompt
                    self.seed = seed
                    print()
                    print(dim("  " + rule("─", 58)))
                    print(
                        ok(
                            f"  ✓ {event['words']:,} words · {format_seconds(event['elapsed'])} · "
                            f"{event['tps']:.1f} tok/s · finish={event['finish']}"
                        )
                    )
                    self.history.append(
                        {
                            "text": story,
                            "seed": seed,
                            "checkpoint": self.checkpoint,
                            "words": event["words"],
                            "title": " ".join(story.split()[:8]),
                        }
                    )
                    if len(self.history) > 25:
                        self.history = self.history[-25:]
                    return event
        except KeyboardInterrupt:
            ENGINE.cancel()
            print(bad("\n  interrupted — the engine is winding down…"))
            return None
        return None

    # ------------------------------------------------------------- helpers
    @staticmethod
    def split_args(raw: str) -> list[str]:
        import shlex

        try:
            return shlex.split(raw)
        except ValueError as exc:
            print(bad(f"could not parse command: {exc}"))
            return []

    def ask(self, prompt: str) -> str:
        return input(accent(prompt)).strip()

    def ensure_story(self) -> bool:
        if self.story:
            return True
        print(bad("no current tale yet — weave one first, or show history."))
        return False

    # ------------------------------------------------------------ commands
    def cmd_weave(self, args: list[str]) -> None:
        prompt = " ".join(args).strip()
        if not prompt and self.last_prompt:
            prompt = self.last_prompt
            print(dim(f"· using saved spark: {prompt}"))
        elif not prompt:
            print(dim("pick a spark, or type your own:\n"))
            for i, spark in enumerate(SPARKS, 1):
                print(f"   {i:>2}.  {spark}")
            choice = self.ask("\nspark number, text, or blank for random › ")
            if not choice:
                prompt = random.choice(SPARKS)
            elif choice.isdigit() and 1 <= int(choice) <= len(SPARKS):
                prompt = SPARKS[int(choice) - 1]
            else:
                prompt = choice
        self.generate(prompt, seed=self.seed, action="weave")

    def cmd_another(self, args: list[str]) -> None:
        if not self.last_prompt:
            print(bad("no spark yet — use weave first."))
            return
        seed = (
            int(args[0]) if args and args[0].isdigit() else random.randrange(2**31 - 1)
        )
        print(dim(f"· same spark, seed {seed}"))
        self.generate(self.last_prompt, seed=seed, action="another")

    def cmd_continue(self, args: list[str]) -> None:
        if not self.ensure_story():
            return
        if args and args[0].isdigit():
            self.max_new_tokens = int(args[0])
        self.generate(self.story, seed=self.seed, show_prompt=False, action="continue")

    def cmd_spark(self, args: list[str]) -> None:
        if not args:
            for i, spark in enumerate(SPARKS, 1):
                print(f"   {i:>2}.  {spark}")
            print(dim("use `spark N` to choose, or `spark random`"))
            return
        arg = args[0].lower()
        if arg == "random":
            spark = random.choice(SPARKS)
            print(ok(spark))
            self.last_prompt = spark
            return
        if arg.isdigit() and 1 <= int(arg) <= len(SPARKS):
            spark = SPARKS[int(arg) - 1]
            print(ok(spark))
            self.last_prompt = spark
            return
        spark = " ".join(args)
        self.last_prompt = spark
        print(ok(spark))

    def cmd_preset(self, args: list[str]) -> None:
        if not args:
            for key, preset in PRESETS.items():
                marker = "→" if key == self.preset_id else " "
                print(
                    f"   {marker} {key:<8} temp={preset['temperature']} top_k={preset['top_k']} top_p={preset['top_p']} rp={preset['repetition_penalty']}  · {preset['note']}"
                )
            return
        self.apply_preset(args[0])

    def cmd_settings(self, args: list[str]) -> None:
        print()
        print(gold("  ── dials ───────────────────────────"))
        rows = [
            ("ink", f"{self.checkpoint} ({CHECKPOINTS[self.checkpoint]['label']})"),
            ("preset", self.preset_id),
            ("tokens", str(self.max_new_tokens)),
            ("temperature", str(self.temperature)),
            ("top_k", str(self.top_k)),
            ("top_p", str(self.top_p)),
            ("repetition", str(self.repetition_penalty)),
            ("seed", str(self.seed)),
            ("tidy ending", "on" if self.tidy_ending else "off"),
            ("halt phrase", repr(self.halt_phrase) if self.halt_phrase else "off"),
            (
                "current tale",
                f"{word_count(self.story):,} words" if self.story else "(empty)",
            ),
        ]
        for key, value in rows:
            print(f"   {key:<14} {value}")
        print()

    def cmd_set(self, args: list[str]) -> None:
        if len(args) < 2:
            print(
                dim(
                    "usage: set <temperature|topk|topp|rp|tokens|seed|tidy|halt> <value>"
                )
            )
            return
        key, value = args[0].lower(), " ".join(args[1:]).strip()
        try:
            if key in {"temperature", "temp"}:
                self.temperature = float(value)
                self.preset_id = "custom"
            elif key in {"topk", "top_k", "k"}:
                self.top_k = int(value)
                self.preset_id = "custom"
            elif key in {"topp", "top_p", "p"}:
                self.top_p = float(value)
                self.preset_id = "custom"
            elif key in {"rp", "repetition", "repetition_penalty", "rep"}:
                self.repetition_penalty = float(value)
                self.preset_id = "custom"
            elif key in {"tokens", "max_new_tokens", "length"}:
                self.max_new_tokens = int(value)
            elif key == "seed":
                self.seed = int(value)
            elif key == "tidy":
                self.tidy_ending = value.lower() in {"on", "true", "yes", "1"}
            elif key == "halt":
                self.halt_phrase = (
                    "" if value.lower() in {"off", "none", "clear"} else value
                )
            else:
                print(bad(f"unknown dial {key!r}"))
                return
        except ValueError as exc:
            print(bad(f"bad value for {key}: {exc}"))
            return
        print(ok(f"set {key} → {value}"))

    def _save_text(self, text: str, name: str | None = None) -> Path:
        STORY_DIR.mkdir(parents=True, exist_ok=True)
        slug = slugify(name or text)
        path = STORY_DIR / f"{slug}.txt"
        n = 2
        while path.exists():
            path = STORY_DIR / f"{slug}_{n}.txt"
            n += 1
        path.write_text(text.rstrip() + "\n", encoding="utf-8")
        return path

    def cmd_save(self, args: list[str]) -> None:
        if not self.ensure_story():
            return
        path = self._save_text(self.story, " ".join(args).strip() or None)
        print(ok(f"saved → {path}"))

    def cmd_show(self, args: list[str]) -> None:
        if args and args[0].isdigit():
            idx = int(args[0]) - 1
            if 0 <= idx < len(self.history):
                print(self.history[idx]["text"])
                return
            print(bad(f"history only has {len(self.history)} tales"))
            return
        if self.story:
            print(self.story)
            return
        if self.history:
            print(dim(f"no current tale; showing history item #{len(self.history)}\n"))
            print(self.history[-1]["text"])
            return
        print(bad("no tales yet."))

    def cmd_history(self, args: list[str]) -> None:
        if not self.history:
            print(dim("this session has no tales yet."))
            return
        for i, item in enumerate(self.history, 1):
            print(
                f"   {i:>2}.  seed={item['seed']:<10} words={item['words']:<6,}  {item['title']}"
            )

    def cmd_batch(self, args: list[str]) -> None:
        if not args:
            count_s = self.ask("how many variations? [5] › ") or "5"
        else:
            count_s = args[0]
        try:
            count = max(1, min(40, int(count_s)))
        except ValueError:
            print(bad("batch count must be a number"))
            return
        prompt = (
            " ".join(args[1:]).strip()
            if len(args) > 1
            else (self.last_prompt or random.choice(SPARKS))
        )
        base_seed = self.seed
        saved = []
        for i in range(count):
            seed = base_seed + i
            print(dim(f"\n  ─── variation {i + 1}/{count} · seed {seed} ───"))
            event = self.generate(prompt, seed=seed, action=f"batch {i + 1}/{count}")
            if event and event.get("story"):
                path = self._save_text(event["story"], f"batch_{i + 1}_{prompt}")
                saved.append(path)
                print(ok(f"  saved → {path}"))
        print(ok(f"  batch complete: {len(saved)}/{count} stories saved"))

    def cmd_ink(self, args: list[str]) -> None:
        status = ENGINE.status()
        infos = status["checkpoints"]
        if args and args[0] in ("best", "latest"):
            self.load(args[0])
            return
        for key, info in infos.items():
            marker = "→" if key == self.checkpoint else " "
            if not info.get("exists"):
                line = f"   {marker} {key:<6} missing"
            else:
                state = "awake" if info.get("resident") else "asleep"
                line = f"   {marker} {key:<6} {state:<6} {info.get('size_mb')} MB"
                if info.get("step") is not None:
                    line += f" · step {info['step']}"
                if info.get("val_loss") is not None:
                    line += f" · val {info['val_loss']:.4f}"
            print(line)
        print(
            dim(
                "  use `ink best` for the current 5x run; optional `model.pt` only if a fresh resume checkpoint is present."
            )
        )

    def cmd_wake(self, args: list[str]) -> None:
        name = args[0] if args and args[0] in ("best", "latest") else self.checkpoint
        self.load(name)

    def cmd_status(self, args: list[str]) -> None:
        status = ENGINE.status()
        print()
        print(gold("  ── engine ─────────────────────────"))
        print(f"   resident        {status.get('resident') or '(none)'}")
        print(f"   device          {status.get('device')}")
        print(f"   threads         {status.get('threads')}")
        print(f"   loading         {status.get('loading_which') or '—'}")
        print(f"   selected        {self.checkpoint_info()}")
        print(f"   stories/saved   {len(self.history)} in session · {STORY_DIR}")
        print()

    def cmd_help(self, args: list[str]) -> None:
        print(__doc__)

    def cmd_quit(self, args: list[str]) -> None:
        raise EOFError

    COMMANDS = {
        "weave": cmd_weave,
        "new": cmd_weave,
        "write": cmd_weave,
        "another": cmd_another,
        "again": cmd_another,
        "continue": cmd_continue,
        "spark": cmd_spark,
        "preset": cmd_preset,
        "settings": cmd_settings,
        "set": cmd_set,
        "save": cmd_save,
        "show": cmd_show,
        "history": cmd_history,
        "batch": cmd_batch,
        "ink": cmd_ink,
        "wake": cmd_wake,
        "status": cmd_status,
        "help": cmd_help,
        "?": cmd_help,
        "quit": cmd_quit,
        "exit": cmd_quit,
    }

    def repl(self) -> None:
        print()
        print(accent("  iniesta · cli"))
        print(dim("  TinyTale story engine · best.pt"))
        print(dim(f"  {self.checkpoint_info()}"))
        print(
            dim(f"  {self.preset_id} · {self.max_new_tokens} tokens · seed {self.seed}")
        )
        print(dim("  type `help` for keys · `quit` to rest the inkwell"))
        while True:
            try:
                raw = input(accent("\n  iniesta › ")).strip()
            except EOFError:
                print("\n  · the inkwell rests.")
                break
            except KeyboardInterrupt:
                print(dim("\n  (interrupted — type quit to leave)"))
                continue
            if not raw:
                continue
            parts = self.split_args(raw)
            if not parts:
                continue
            command, args = parts[0].lower(), parts[1:]
            handler = self.COMMANDS.get(command)
            if handler is None:
                print(bad(f"unknown command {command!r} — try `help`"))
                continue
            try:
                handler(self, args)
            except EOFError:
                print("\n  · the inkwell rests.")
                break
            except Exception as exc:  # keep the REPL alive
                print(bad(f"✗ {type(exc).__name__}: {exc}"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive iniesta CLI for the TinyTale story engine.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n  ./cli.py\n  ./cli.py --prompt 'Once upon a time' --preset balanced --tokens 400\n  ./cli.py --batch 8\n",
    )
    parser.add_argument("--checkpoint", choices=["best", "latest"], default="best")
    parser.add_argument("--prompt", help="spark to weave")
    parser.add_argument("--preset", choices=list(PRESETS), default=None)
    parser.add_argument("--tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--list-presets", action="store_true")
    parser.add_argument("--list-sparks", action="store_true")
    args = parser.parse_args()

    cli = StoryCLI(args.checkpoint)
    if args.list_presets:
        for key, preset in PRESETS.items():
            print(
                f"{key:<8} temp={preset['temperature']} top_k={preset['top_k']} top_p={preset['top_p']} rp={preset['repetition_penalty']}  · {preset['note']}"
            )
        return
    if args.list_sparks:
        for spark in SPARKS:
            print(spark)
        return

    # Apply CLI overrides silently; the engine/announce lines stay clean.
    if args.preset:
        cli.apply_preset(args.preset, silent=True)
    if args.tokens is not None:
        cli.max_new_tokens = args.tokens
    if args.temperature is not None:
        cli.temperature = args.temperature
        cli.preset_id = "custom"
    if args.top_k is not None:
        cli.top_k = args.top_k
        cli.preset_id = "custom"
    if args.top_p is not None:
        cli.top_p = args.top_p
        cli.preset_id = "custom"
    if args.repetition_penalty is not None:
        cli.repetition_penalty = args.repetition_penalty
        cli.preset_id = "custom"
    if args.seed is not None:
        cli.seed = args.seed

    if not cli.load(args.checkpoint):
        raise SystemExit(1)
    if args.batch is not None:
        cli.cmd_batch([str(args.batch)] + ([args.prompt] if args.prompt else []))
        return
    if args.prompt:
        cli.generate(args.prompt, seed=cli.seed, action="weave")
        return
    cli.repl()


if __name__ == "__main__":
    main()
