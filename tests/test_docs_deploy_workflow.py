"""The docs site's publish job outlasts a lagging artifact listing.

Contract, from actions/deploy-pages#451 and 0.8.0's three failed deploys on
2026-12-10: deploy-pages looks its artifact up by name in the run's artifact
list, and that list can miss an artifact finalized moments earlier in the same
job, for seconds to minutes, and for hours at a stretch. A lookup with no
delay before it reads the same stale list. The longest lag seen here was under
3 minutes: the release run's first artifact was listed by its re-run's lookup
3 minutes later. A failed lookup creates no deployment, so a second try is
safe. So the publish job must:

* deploy the artifact it uploaded, on every try;
* try the deploy again after a failed try, after a wait;
* make its last try at least 3 minutes after the upload;
* fail when the last try fails, so a site that was never deployed shows red.

These read the workflow file: the job's behaviour on GitHub cannot be run here.
"""

import pathlib
import re

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "docs-deploy.yml"

# The release run's first artifact was not listed 0.5 s after its upload, and
# was listed 3 minutes later.
LONGEST_LAG_SEEN_S = 180


def _publish_steps():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["publish"]["steps"]


def _uses(step, action):
    return step.get("uses", "").startswith(f"actions/{action}@")


def _wait_s(steps):
    """Seconds slept by ``steps`` when each of them runs."""
    total = 0
    for step in steps:
        match = re.fullmatch(r"\s*sleep (\d+)\s*", step.get("run") or "")
        total += int(match.group(1)) if match else 0
    return total


def _upload_and_deploys():
    steps = _publish_steps()
    upload = next(i for i, s in enumerate(steps) if _uses(s, "upload-pages-artifact"))
    deploys = [i for i, s in enumerate(steps) if _uses(s, "deploy-pages")]
    return steps, upload, deploys


def test_every_deploy_try_deploys_the_uploaded_artifact():
    steps, upload, deploys = _upload_and_deploys()
    name = steps[upload]["with"]["name"]
    assert deploys and all(i > upload for i in deploys)
    assert all(steps[i]["with"]["artifact_name"] == name for i in deploys)


def test_a_failed_deploy_is_tried_again_after_a_wait():
    steps, upload, deploys = _upload_and_deploys()
    assert len(deploys) >= 2
    for before, after in zip(deploys, deploys[1:]):
        assert steps[before].get("continue-on-error") is True
        failed = rf"steps\.{steps[before]['id']}\.outcome\s*==\s*'failure'"
        assert re.search(failed, steps[after].get("if", ""))
        assert _wait_s(steps[before + 1 : after]) > 0


def test_the_last_try_comes_after_the_longest_listing_lag_seen():
    steps, upload, deploys = _upload_and_deploys()
    assert _wait_s(steps[upload + 1 : deploys[-1]]) >= LONGEST_LAG_SEEN_S


def test_the_job_fails_when_every_try_fails():
    steps, _, deploys = _upload_and_deploys()
    assert not steps[deploys[-1]].get("continue-on-error", False)
