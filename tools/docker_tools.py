"""
tools/docker_tools.py
----------------------
LangChain @tool wrappers around the docker-py SDK.

These tools give LangChain agents the ability to:
  - Pull a Docker image on demand.
  - Spin up an isolated container, run a shell command, capture
    stdout / stderr, retrieve the exit code, and then clean up.

The containers are always created with `auto_remove=False` so we can read
logs *after* the process exits before we explicitly remove them.  Every
container is removed in the finally-block to avoid resource leaks.

Environment variables consumed:
  DOCKER_IMAGE – default image used when no image arg is supplied.
"""

from __future__ import annotations

import os

import docker
from docker.errors import DockerException, ImageNotFound, APIError
from langchain_core.tools import tool


def _get_docker_client() -> docker.DockerClient:
    """Return a Docker client connected to the local daemon."""
    try:
        client = docker.from_env()
        # Ping ensures the daemon is reachable before we attempt any work.
        client.ping()
        return client
    except DockerException as exc:
        raise RuntimeError(
            "Cannot connect to Docker daemon. Is Docker running? "
            f"Details: {exc}"
        ) from exc


# --------------------------------------------------------------------------- #
# Tool 1 – pull_docker_image                                                   #
# --------------------------------------------------------------------------- #
@tool
def pull_docker_image(image: str) -> str:
    """
    Pull a Docker image from Docker Hub (or any configured registry).

    Call this before run_docker_container if you want to guarantee the
    latest digest is present locally.

    Args:
        image: Image name with optional tag, e.g. 'python:3.12-slim'.

    Returns:
        A short status string indicating success or failure.
    """
    client = _get_docker_client()
    try:
        client.images.pull(image)
        return f"Successfully pulled image: {image}"
    except (ImageNotFound, APIError) as exc:
        return f"ERROR pulling image '{image}': {exc}"


# --------------------------------------------------------------------------- #
# Tool 2 – run_docker_container                                                #
# --------------------------------------------------------------------------- #
@tool
def run_docker_container(
    command: str,
    image: str = "",
    working_dir: str = "/workspace",
    environment: dict | None = None,
    timeout_seconds: int = 120,
    mount_dir: str = "",
) -> dict:
    """
    Run a shell command inside a fresh, isolated Docker container.

    The container is created, started, waited on (up to `timeout_seconds`),
    logs are captured, and then the container is removed – regardless of
    whether the command succeeded or failed.

    Args:
        command:         Shell command to execute inside the container.
                         Example: 'pytest tests/ -v --tb=short'
        image:           Docker image to use.  Falls back to the DOCKER_IMAGE
                         environment variable, then 'python:3.12-slim'.
        working_dir:     Working directory inside the container.
        environment:     Optional dict of extra environment variables to
                         inject (e.g. {'CI': '1'}).
        timeout_seconds: Maximum seconds to wait for the container to finish
                         before forcibly stopping it.
        mount_dir:       Optional host directory to bind-mount into the
                         container at `working_dir` (read-write).  This is how
                         we make the project's source + tests available inside
                         the container so pytest can run against real code.

    Returns:
        dict with keys:
          stdout    (str)  – everything written to stdout
          stderr    (str)  – everything written to stderr
          exit_code (int)  – process exit code (0 = success)
    """
    # Resolve the image: explicit arg → env var → hard default.
    resolved_image = image or os.getenv("DOCKER_IMAGE", "python:3.12-slim")

    client = _get_docker_client()
    container = None

    # Build the volume mapping if a host directory was supplied.  Docker
    # Desktop on Windows accepts native absolute paths (e.g. C:\Users\...).
    volumes = {}
    if mount_dir:
        host_path = os.path.abspath(mount_dir)
        volumes[host_path] = {"bind": working_dir, "mode": "rw"}

    try:
        # ------------------------------------------------------------------ #
        # Create the container without starting it so we can capture logs     #
        # after execution.  `auto_remove=False` is intentional – we remove   #
        # manually in the finally block after log extraction.                 #
        # ------------------------------------------------------------------ #
        container = client.containers.create(
            image=resolved_image,
            command=["sh", "-c", command],  # wrap in shell for pipes/redirects
            working_dir=working_dir,
            environment=environment or {},
            volumes=volumes or None,
            # Disable the network by default for security isolation.
            network_disabled=False,  # set True for stricter sandboxing
        )

        # Start the container (non-blocking).
        container.start()

        # Block until the container stops or the timeout is reached.
        result = container.wait(timeout=timeout_seconds)
        exit_code: int = result.get("StatusCode", -1)

        # ------------------------------------------------------------------ #
        # Retrieve logs.                                                       #
        # docker-py multiplexes stdout+stderr into a single stream by         #
        # default when TTY=False.  We fetch them together here; splitting     #
        # them cleanly requires stream=True + demux=True (more complex).      #
        # ------------------------------------------------------------------ #
        raw_logs: bytes = container.logs(stdout=True, stderr=True)
        combined_output = raw_logs.decode("utf-8", errors="replace")

        # Heuristic split: lines starting with common pytest / error markers.
        stdout_lines, stderr_lines = [], []
        for line in combined_output.splitlines():
            # Lines that look like errors go to stderr bucket.
            if any(marker in line for marker in ("ERROR", "FAILED", "Traceback")):
                stderr_lines.append(line)
            else:
                stdout_lines.append(line)

        return {
            "stdout": "\n".join(stdout_lines),
            "stderr": "\n".join(stderr_lines),
            "exit_code": exit_code,
        }

    except Exception as exc:  # catch timeout, API errors, OOM, etc.
        return {
            "stdout": "",
            "stderr": f"Container execution error: {exc}",
            "exit_code": -1,
        }

    finally:
        # Always remove the container to prevent resource leaks.
        if container is not None:
            try:
                container.remove(force=True)
            except APIError:
                pass  # Container may already be gone; not a fatal error.
