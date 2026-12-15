# -*- coding: utf-8 -*-

"""
Checks of the GitHub Actions workflow .github/workflows/docker.yml.

The workflow cannot run locally, so these tests pin down the properties that broke or
were found wrong on 2026-12-15: the image was not published because the report upload
failed (missing permission while the repository was private), actions ran on the
deprecated Node.js 20, the scanner was taken from a moving branch, and the digest line
read an output that does not exist.
"""

import re
from pathlib import Path
from typing import Any, Dict, List

import pytest
import yaml


WORKFLOW_PATH = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "docker.yml"

# Lowest major version of each action that runs on Node.js 24 by default
MIN_NODE24_MAJOR: Dict[str, int] = {
    "actions/checkout": 5,
    "actions/setup-python": 6,
    "actions/upload-artifact": 6,
    "docker/setup-buildx-action": 4,
    "docker/login-action": 4,
    "docker/metadata-action": 6,
    "docker/build-push-action": 7,
    "github/codeql-action/upload-sarif": 4,
}

# Publishers whose actions may be referenced by major version tag
TRUSTED_PUBLISHERS = ("actions/", "github/", "docker/")


@pytest.fixture(scope="module")
def workflow() -> Dict[str, Any]:
    """Parsed workflow. PyYAML reads the key `on` as boolean True; it is renamed back."""
    data = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    if True in data:
        data["on"] = data.pop(True)
    return data


def _all_steps(workflow: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every step of every job, in order."""
    return [step for job in workflow["jobs"].values() for step in job.get("steps", [])]


def _step(workflow: Dict[str, Any], name: str) -> Dict[str, Any]:
    """The step with the given name (fails the test if missing)."""
    matches = [step for step in _all_steps(workflow) if step.get("name") == name]
    assert len(matches) == 1, f"expected exactly one step named {name!r}"
    return matches[0]


class TestTriggersAndPermissions:
    """When the workflow runs and what its token may do."""

    def test_runs_on_main_and_release_tags(self, workflow):
        """
        What it does: Reads the triggers.
        Purpose: Ensure a release tag publishes versioned images, not only pushes to main.
        """
        push = workflow["on"]["push"]
        assert push["branches"] == ["main"]
        assert push["tags"] == ["v*"]

    def test_default_permissions_are_read_only(self, workflow):
        """
        What it does: Reads the top-level token permissions.
        Purpose: Ensure jobs get write access only where they declare it.
        """
        assert workflow["permissions"] == {"contents": "read"}

    def test_build_job_can_upload_the_report_in_private_repositories(self, workflow):
        """
        What it does: Reads the build job's permissions.
        Purpose: The first publication ran while the repository was private, and
                 upload-sarif failed with "Resource not accessible by integration"
                 for lack of actions: read.
        """
        permissions = workflow["jobs"]["build"]["permissions"]
        assert permissions["packages"] == "write"
        assert permissions["security-events"] == "write"
        assert permissions["actions"] == "read"


class TestActionVersions:
    """Which versions of third-party code the workflow runs."""

    def test_no_action_follows_a_moving_branch(self, workflow):
        """
        What it does: Looks at every `uses:` reference.
        Purpose: Ensure no step runs whatever is on a branch today (the scanner used @master).
        """
        for step in _all_steps(workflow):
            if "uses" in step:
                ref = step["uses"].split("@", 1)[1]
                assert ref not in ("master", "main"), step["uses"]

    def test_other_publishers_are_pinned_to_a_commit(self, workflow):
        """
        What it does: Checks actions outside GitHub and Docker.
        Purpose: Ensure they are pinned to a full commit, as GitHub's hardening guide advises.
        """
        for step in _all_steps(workflow):
            uses = step.get("uses", "")
            if uses and not uses.startswith(TRUSTED_PUBLISHERS):
                assert re.fullmatch(r"[0-9a-f]{40}", uses.split("@", 1)[1]), uses

    def test_actions_run_on_node24(self, workflow):
        """
        What it does: Compares each action's major version with the first Node.js 24 one.
        Purpose: Ensure no step runs on the deprecated Node.js 20 runtime.
        """
        seen = set()
        for step in _all_steps(workflow):
            uses = step.get("uses", "")
            name, _, ref = uses.partition("@")
            if name in MIN_NODE24_MAJOR:
                seen.add(name)
                major = int(re.fullmatch(r"v(\d+)(\.\d+)*", ref).group(1))
                assert major >= MIN_NODE24_MAJOR[name], uses
        assert seen == set(MIN_NODE24_MAJOR), f"not checked: {set(MIN_NODE24_MAJOR) - seen}"


class TestScanDoesNotBlockPublishing:
    """The vulnerability scan reports; it must not stop the image."""

    def test_scanner_reports_only(self, workflow):
        """
        What it does: Reads the scanner step.
        Purpose: Ensure neither findings nor a scanner failure stop the build.
        """
        step = _step(workflow, "Run Trivy vulnerability scanner")
        assert step["with"]["exit-code"] == "0"
        assert step["continue-on-error"] is True

    def test_report_upload_cannot_fail_the_job(self, workflow):
        """
        What it does: Reads the upload step.
        Purpose: Ensure a failed upload (the 2026-12-15 failure) no longer skips the
                 image test and publication, and nothing is uploaded without a report.
        """
        step = _step(workflow, "Upload Trivy results to GitHub Security")
        assert step["continue-on-error"] is True
        assert "hashFiles('trivy-results.sarif')" in step["if"]

    def test_publication_follows_the_scan(self, workflow):
        """
        What it does: Checks the order of the build job's steps.
        Purpose: Ensure the image is still tested before it is published.
        """
        names = [step.get("name") for step in workflow["jobs"]["build"]["steps"]]
        assert names.index("Upload Trivy results to GitHub Security") < names.index("Test Docker image")
        assert names.index("Test Docker image") < names.index("Build and push Docker image")


class TestImageTagsAndDigest:
    """Tags and digest of the published image."""

    def test_commit_tag_only_for_branches(self, workflow):
        """
        What it does: Reads the commit-based tag rule.
        Purpose: {{branch}} is empty for tag pushes, which would produce an invalid
                 "-<sha>" image tag.
        """
        tags = _step(workflow, "Extract metadata for Docker")["with"]["tags"]
        sha_rule = next(line.strip() for line in tags.splitlines() if line.strip().startswith("type=sha"))
        assert "enable=${{ startsWith(github.ref, 'refs/heads/') }}" in sha_rule

    def test_digest_comes_from_the_push_step(self, workflow):
        """
        What it does: Reads the digest step.
        Purpose: The metadata step has no digest output; the line used to print nothing.
        """
        push = _step(workflow, "Build and push Docker image")
        assert push["id"] == "push"
        assert "steps.push.outputs.digest" in _step(workflow, "Image digest")["run"]

    def test_local_test_image_name_is_consistent(self, workflow):
        """
        What it does: Compares the local image name across build, scan and tests.
        Purpose: Ensure the scan and the tests look at the image that was just built.
        """
        built = _step(workflow, "Build Docker image")["with"]["tags"]
        assert _step(workflow, "Run Trivy vulnerability scanner")["with"]["image-ref"] == built
        assert _step(workflow, "Test Docker image")["run"].count(f"docker run --rm {built}") == 3
