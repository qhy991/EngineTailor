"""Exercise the GitHub issue/PR contract without posting real comments."""
import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/issue_handoff.py"
spec = importlib.util.spec_from_file_location("issue_handoff", SCRIPT)
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)

BODY = "## Goal\nWork.\n\n## Blocks\n- #14\n- https://github.com/other/repo/issues/18\n\n## Blocked by\nNone.\n"


class FakeGitHub:
    def __init__(self, body=BODY):
        self.issue = {"body": body, "state": "open"}
        self.pr = {"number": 83, "body": "Issue: #12", "merged": True}
        self.rows = []
        self.writes = []

    def request(self, method, path, body=None):
        if method == "GET":
            return self.pr if "/pulls/" in path else self.issue
        self.writes.append((method, path, body))
        if method == "POST":
            self.rows.append({"id": len(self.rows) + 1, "body": body["body"], "user": {"login": handoff.BOT}})
        elif method == "PATCH":
            next(c for c in self.rows if c["id"] == int(path.rsplit("/", 1)[-1]))["body"] = body["body"]
        return {}

    def comments(self, path):
        return iter(self.rows)


def event(action="closed", merged=True, branch="main"):
    return {"action": action, "repository": {"full_name": "qhy991/EngineTailor"},
            "pull_request": {"number": 83, "body": "Issue: #12\n\nChange.", "merged": merged,
                             "base": {"ref": branch}}}


class HandoffTests(unittest.TestCase):
    def test_merge_posts_prompt_and_only_blocks_references(self):
        api = FakeGitHub(BODY.replace("None.", "- #3"))
        handoff.run(event(), api)
        comment = api.rows[0]["body"]
        self.assertIn(handoff.PROMPT, comment)
        self.assertIn("https://github.com/qhy991/EngineTailor/issues/14", comment)
        self.assertIn("https://github.com/other/repo/issues/18", comment)
        self.assertNotIn("/issues/3", comment)
        self.assertIn("every prerequisite is complete", comment)
        self.assertEqual(api.writes[0][1], "/repos/qhy991/EngineTailor/issues/83/comments")

    def test_closed_unmerged_pr_has_no_api_calls_or_comment(self):
        class NoCalls:
            def request(self, *args):
                raise AssertionError("Unmerged PR must not make API calls")
        self.assertIn("no handoff", handoff.run(event(merged=False), NoCalls()))

    def test_open_pr_validates_without_posting(self):
        api = FakeGitHub()
        self.assertIn("Issue #12", handoff.run(event("opened", False), api))
        self.assertEqual(api.writes, [])

    def test_missing_or_blank_dependencies_fail_validation(self):
        for body in ["## Blocks\nNone.", "## Blocks\n\n## Blocked by\nNone."]:
            with self.subTest(body=body), self.assertRaises(ValueError):
                handoff.run(event("edited", False), FakeGitHub(body))

    def test_none_is_explicit_and_not_a_subagent_task(self):
        api = FakeGitHub("### Blocks\nNone.\n\n### Blocked by\nNone.")
        handoff.run(event(), api)
        self.assertIn("No downstream subagent work is scheduled", api.rows[0]["body"])

    def test_rerun_does_not_duplicate_and_updates_changed_dependencies(self):
        api = FakeGitHub()
        handoff.run(event(), api)
        handoff.run(event(), api)
        self.assertEqual(len(api.writes), 1)
        api.issue["body"] = BODY.replace("#14", "#15")
        handoff.run(event(), api)
        self.assertEqual(len(api.rows), 1)
        self.assertEqual(api.writes[-1][0], "PATCH")
        self.assertIn("/issues/15", api.rows[0]["body"])

    def test_merge_rerun_reads_the_current_pr_body(self):
        api = FakeGitHub()
        stale = event()
        stale["pull_request"]["body"] = "Missing old issue link"
        handoff.run(stale, api)
        self.assertIn("Owning issue: #12", api.rows[0]["body"])

    def test_human_marker_cannot_replace_workflow_comment(self):
        api = FakeGitHub()
        api.rows = [{"id": 1, "body": handoff.MARKER, "user": {"login": "someone"}}]
        handoff.run(event(), api)
        self.assertEqual(api.rows[0]["body"], handoff.MARKER)
        self.assertEqual(api.writes[0][0], "POST")

    def test_non_default_branch_merge_is_supported(self):
        for branch in ["base", "campaign/example", "target/example", "codex/example"]:
            api = FakeGitHub()
            handoff.run(event(branch=branch), api)
            self.assertEqual(len(api.rows), 1)

    def test_pull_request_cannot_be_the_owning_issue(self):
        api = FakeGitHub()
        api.issue["pull_request"] = {}
        with self.assertRaisesRegex(ValueError, "pull request"):
            handoff.run(event("opened", False), api)

    def test_bad_merged_declaration_posts_actionable_handoff(self):
        api = FakeGitHub("Missing fields")
        handoff.run(event(), api)
        self.assertIn(handoff.PROMPT, api.rows[0]["body"])
        self.assertIn("Do not start follow-up work yet", api.rows[0]["body"])

    def test_text_is_not_executed_and_non_references_are_rejected(self):
        for value in ["None.\n#14", "$(touch /tmp/no)", "#14 extra instructions", "https://evil.example/issues/1"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                handoff.references(value, "qhy991/EngineTailor")
        self.assertEqual(handoff.references("#14\n- #14", "qhy991/EngineTailor"),
                         ["https://github.com/qhy991/EngineTailor/issues/14"])

    def test_owning_issue_must_be_unique_same_repository_and_outside_code(self):
        for body in ["Issue: #1\nIssue: #2", "```\nIssue: #1\n```", "Issue: https://github.com/other/repo/issues/1"]:
            with self.subTest(body=body), self.assertRaises(ValueError):
                handoff.owning_issue(body, "qhy991/EngineTailor")
        self.assertEqual(handoff.owning_issue("Issue: https://github.com/qhy991/EngineTailor/issues/12", "qhy991/EngineTailor"), 12)


if __name__ == "__main__":
    unittest.main()
