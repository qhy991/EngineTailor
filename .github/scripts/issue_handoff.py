"""Validate issue dependencies and post one handoff on a merged pull request."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

MARKER = "<!-- enginetailor:dependency-handoff:v1 -->"
PROMPT = "Please start using subagents to resolve the issues listed under Blocks."
BOT = "github-actions[bot]"


def without_code(text: str) -> str:
    return re.sub(r"(?ms)^\s*(```|~~~).*?^\s*\1\s*$", "", text or "")


def section(body: str, label: str) -> str:
    lines = without_code(body).splitlines()
    found = []
    for index, line in enumerate(lines):
        heading = re.fullmatch(r"\s*#{1,6}\s+(.+?)\s*#*\s*", line)
        if heading and heading.group(1).casefold() == label.casefold():
            value = []
            for following in lines[index + 1:]:
                if re.match(r"\s*#{1,6}\s+", following):
                    break
                value.append(following)
            found.append("\n".join(value).strip())
    if len(found) != 1 or not found[0]:
        raise ValueError(f"Issue must have exactly one nonempty {label} section; use None. when empty.")
    return found[0]


def references(value: str, repository: str) -> list[str]:
    if re.fullmatch(r"None\.?", value.strip(), flags=re.IGNORECASE):
        return []
    result = []
    for line in value.splitlines():
        line = re.sub(r"^\s*[-*]\s+", "", line).strip()
        if not line:
            continue
        local = re.fullmatch(r"#([1-9][0-9]*)", line)
        remote = re.fullmatch(r"https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/issues/([1-9][0-9]*)/?", line)
        if local:
            url = f"https://github.com/{repository}/issues/{local.group(1)}"
        elif remote:
            url = f"https://github.com/{remote.group(1)}/issues/{remote.group(2)}"
        else:
            raise ValueError("Dependencies must contain one #NUMBER or full GitHub issue URL per line, or None.")
        if url not in result:
            result.append(url)
    if not result:
        raise ValueError("Empty dependency list; write None. explicitly.")
    return result


def owning_issue(body: str, repository: str) -> int:
    declarations = re.findall(r"(?mi)^\s*Issue:\s*(\S[^\n]*)$", without_code(body))
    if len(declarations) != 1:
        raise ValueError("PR body must contain exactly one Issue: #NUMBER line.")
    refs = references(declarations[0], repository)
    prefix = f"https://github.com/{repository}/issues/"
    if len(refs) != 1 or not refs[0].startswith(prefix):
        raise ValueError("The owning issue must be an issue in this repository.")
    return int(refs[0].removeprefix(prefix))


def handoff_body(issue_number: int | None, blocks: list[str], error: str | None = None) -> str:
    lines = [MARKER, "## Dependency handoff", "", PROMPT, ""]
    if error:
        lines += ["The issue dependency declaration could not be validated. Do not start follow-up work yet.",
                  "", error, "", "Fix the issue link or dependency sections, then rerun this workflow."]
    else:
        lines += [f"Owning issue: #{issue_number}", "", "### Blocks", ""]
        lines += [f"- {url}" for url in blocks] if blocks else ["None. No downstream subagent work is scheduled."]
        lines += ["", "Before starting a listed issue, read its current Blocked by section and verify that every prerequisite is complete.",
                  "Start only open, ready issues that are not already owned by another agent. Keep the issue-first and linked-PR workflow."]
    return "\n".join(lines) + "\n"


class GitHub:
    def __init__(self, token: str, api_url: str = "https://api.github.com"):
        self.token, self.api_url = token, api_url.rstrip("/")

    def request(self, method: str, path: str, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = Request(self.api_url + path, data=data, method=method, headers={
            "Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "EngineTailor-dependency-handoff",
            "Content-Type": "application/json",
        })
        with urlopen(request, timeout=30) as response:
            return json.load(response)

    def comments(self, path: str):
        page = 1
        while True:
            rows = self.request("GET", f"{path}?per_page=100&page={page}")
            yield from rows
            if len(rows) < 100:
                return
            page += 1


def run(event: dict, api: GitHub) -> str:
    pr = event["pull_request"]
    merged = event["action"] == "closed" and pr.get("merged") is True
    if event["action"] == "closed" and not merged:
        return "Closed without merge; no handoff."
    repository = event["repository"]["full_name"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Invalid repository identity.")
    if merged:
        pr = api.request("GET", f"/repos/{repository}/pulls/{int(pr['number'])}")
        if pr.get("merged") is not True:
            return "Current PR is not merged; no handoff."
    issue_number, blocks, error = None, [], None
    try:
        issue_number = owning_issue(pr.get("body") or "", repository)
        issue = api.request("GET", f"/repos/{repository}/issues/{issue_number}")
        if "pull_request" in issue:
            raise ValueError("The owning issue reference points to a pull request.")
        blocks = references(section(issue.get("body") or "", "Blocks"), repository)
        references(section(issue.get("body") or "", "Blocked by"), repository)
    except ValueError as exc:
        if not merged:
            raise
        error = str(exc)
    if not merged:
        return f"Issue #{issue_number} has explicit Blocks and Blocked by sections."
    body = handoff_body(issue_number, blocks, error)
    path = f"/repos/{repository}/issues/{int(pr['number'])}/comments"
    existing = next((c for c in api.comments(path)
                     if c.get("user", {}).get("login") == BOT and MARKER in (c.get("body") or "")), None)
    if existing:
        if existing["body"] != body:
            api.request("PATCH", f"/repos/{repository}/issues/comments/{int(existing['id'])}", {"body": body})
        return "Existing handoff comment retained or updated."
    api.request("POST", path, {"body": body})
    return "Posted dependency handoff on the merged PR."


if __name__ == "__main__":
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        print(run(event, GitHub(os.environ["GITHUB_TOKEN"], os.environ.get("GITHUB_API_URL", "https://api.github.com"))))
    except Exception as exc:
        print(f"Issue dependency workflow failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
