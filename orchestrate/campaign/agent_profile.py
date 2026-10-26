"""Load private agent settings and launch roles without serializing credentials."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import stat
import sys


ENV_KEYS = frozenset({
    "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY",
    "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_SMALL_FAST_MODEL",
    "OPENAI_BASE_URL", "OPENAI_API_KEY",
})
ROLES = frozenset({"manager", "worker", "first_chaser", "second_chaser"})
MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[A-Za-z0-9._-]+\])?\Z")
EFFORTS = {"codex": {"low", "medium", "high", "xhigh", "max", "ultra"},
           "claude": {"", "low", "medium", "high", "xhigh", "max"}}


def private_environment(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
            raise ValueError("agent env_file must be a regular file with mode 0600")
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError("cannot read agent env_file") from exc
    result = {}
    for number, line in enumerate(lines, 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not separator or key not in ENV_KEYS or key in result or "\0" in value:
            raise ValueError(f"invalid agent environment entry at line {number}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        result[key] = value
    return result


@dataclass(frozen=True)
class Agent:
    backend: str
    model: str
    effort: str
    env_file: Path | None = field(default=None, repr=False)
    config_dir: Path | None = None

    def spec(self) -> str:
        return f"{self.backend}/{self.model}" + (f":{self.effort}" if self.effort else "")

    def metadata(self) -> dict:
        return {"backend": self.backend, "model": self.model, "effort": self.effort,
                "config_dir": str(self.config_dir) if self.config_dir else None,
                "env_keys": sorted(private_environment(self.env_file))}

    def environment(self, inherited: dict[str, str]) -> dict[str, str]:
        # A worker must not inherit its manager's credentials or configuration.
        result = {key: value for key, value in inherited.items()
                  if key not in ENV_KEYS and key not in {"CODEX_HOME", "CLAUDE_CONFIG_DIR"}}
        result.update(private_environment(self.env_file))
        if self.config_dir is not None:
            result["CODEX_HOME" if self.backend == "codex" else "CLAUDE_CONFIG_DIR"] = str(self.config_dir)
        return result


@dataclass(frozen=True)
class Profile:
    agents: dict[str, Agent]
    roles: dict[str, str]

    def agent(self, role: str) -> Agent:
        return self.agents[self.roles[role]]


def load_profile(path: Path | None = None, *, environ: dict[str, str] | None = None) -> Profile | None:
    env = os.environ if environ is None else environ
    raw_path = path or env.get("ENGINETAILOR_AGENT_PROFILE")
    if not raw_path:
        return None
    try:
        data = json.loads(Path(raw_path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("cannot read valid agent profile JSON") from exc
    if (not isinstance(data, dict) or set(data) != {"schema_version", "agents", "roles"}
            or type(data["schema_version"]) is not int or data["schema_version"] != 1
            or not isinstance(data["agents"], dict) or not data["agents"]
            or not isinstance(data["roles"], dict) or set(data["roles"]) != ROLES):
        raise ValueError("agent profile requires schema 1, agents, and all four roles")
    agents = {}
    for identity, entry in data["agents"].items():
        if (not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", identity)
                or not isinstance(entry, dict)
                or not {"backend", "model", "effort"} <= set(entry)
                or set(entry) - {"backend", "model", "effort", "env_file", "config_dir"}
                or not isinstance(entry["backend"], str) or entry["backend"] not in {"codex", "claude"}
                or not isinstance(entry["model"], str) or not MODEL_RE.fullmatch(entry["model"])
                or not isinstance(entry["effort"], str) or entry["effort"] not in EFFORTS[entry["backend"]]):
            raise ValueError("invalid agent profile entry")
        paths = {}
        for key in ("env_file", "config_dir"):
            raw = entry.get(key)
            if raw is not None:
                if not isinstance(raw, str) or not raw or not Path(raw).expanduser().is_absolute() or "\0" in raw or "\n" in raw:
                    raise ValueError("agent paths must be absolute")
                paths[key] = Path(raw).expanduser()
        agent = Agent(entry["backend"], entry["model"], entry["effort"], **paths)
        private_environment(agent.env_file)
        agents[identity] = agent
    if any(not isinstance(value, str) or value not in agents for value in data["roles"].values()):
        raise ValueError("agent profile role references an unknown agent")
    return Profile(agents, data["roles"])


def shell_settings(profile: Profile, role: str) -> str:
    """Only non-secret launch knobs may enter a shell command or its history."""
    agent = profile.agent(role)
    if role == "manager":
        values = {"ENGINETAILOR_MANAGER": agent.backend,
                  "ENGINETAILOR_MANAGER_MODEL": agent.model,
                  "ENGINETAILOR_MANAGER_EFFORT": agent.effort}
        worker = profile.agent("worker")
        values.update(ENGINETAILOR_CAMPAIGN_WORKER=worker.backend,
                      ENGINETAILOR_CAMPAIGN_WORKER_MODEL=worker.model,
                      ENGINETAILOR_CAMPAIGN_WORKER_EFFORT=worker.effort)
    else:
        values = {"ENGINETAILOR_WORKER": agent.backend, "ENGINETAILOR_MODEL": agent.model,
                  "ENGINETAILOR_REASONING_EFFORT": agent.effort}
    config_key = "CODEX_HOME" if agent.backend == "codex" else "CLAUDE_CONFIG_DIR"
    values[config_key] = str(agent.config_dir or Path.home() / (".codex" if agent.backend == "codex" else ".claude"))
    return "unset CODEX_HOME CLAUDE_CONFIG_DIR\n" + "\n".join(
        f"export {key}={shlex.quote(value)}" for key, value in values.items())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("env", "exec", "metadata"))
    parser.add_argument("--role", choices=sorted(ROLES), required=True)
    args, command = parser.parse_known_args(argv)
    try:
        profile = load_profile()
        if args.command == "exec":
            command = command[1:] if command[:1] == ["--"] else command
            if not command:
                raise ValueError("agent exec requires a command")
            env = profile.agent(args.role).environment(dict(os.environ)) if profile else dict(os.environ)
            os.execvpe(command[0], command, env)
        elif command:
            raise ValueError("unexpected agent profile arguments")
        elif profile and args.command == "env":
            print(shell_settings(profile, args.role))
        elif args.command == "metadata":
            print(json.dumps(profile.agent(args.role).metadata() if profile else None))
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print(f"agent profile error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
