"""Confirm the public release and its dependent chart generation, including same-day updates."""
import argparse
import hashlib
import json
import os
import time
import urllib.request

PAGES = "https://secretsatoshis.github.io/Bitcoin-Report-Library/csv/release_manifest.json"
CHARTS = "https://charts.secretsatoshis.com/"
SAMPLE = "Bitcoin_ETF_Cumulative_Flows"


def _read(url):
    with urllib.request.urlopen(f"{url}?t={time.time_ns()}", timeout=15) as response:
        return response.read()


def ready(service, revision, generated_at, read=_read):
    if service == "pages":
        release = json.loads(read(PAGES))
        return (release["revision"], release["generated_at"]) == (revision, generated_at)
    if service != "charts":
        raise ValueError("Unexpected service")
    build = json.loads(read(CHARTS + "build-manifest.json"))
    if (build["source_revision"], build["source_generated_at"]) != (revision, generated_at):
        return False
    expected = build["charts"][SAMPLE]["html_sha256"]
    return hashlib.sha256(read(CHARTS + SAMPLE + ".html")).hexdigest() == expected


def wait(service, revision, generated_at, timeout=720):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if ready(service, revision, generated_at):
                print(f"{service} serves revision {revision} generated {generated_at}")
                return
        except (OSError, ValueError, TypeError, KeyError) as error:
            print(f"{service} not ready ({error}). Retrying.")
        time.sleep(min(15, max(0, deadline - time.monotonic())))
    raise SystemExit(f"{service} did not serve the expected release within {timeout} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=["pages", "charts"])
    wait(parser.parse_args().service, os.environ["REVISION"], os.environ["GENERATED_AT"])
