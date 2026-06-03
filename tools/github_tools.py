"""
tools/github_tools.py
----------------------
LangChain @tool wrappers around the PyGithub REST API.

Each function is decorated with @tool so that:
  1. LangChain agents can discover and call them via tool-calling APIs.
  2. The docstrings become the tool descriptions the LLM sees when deciding
     which tool to invoke.

All functions read GITHUB_TOKEN from the environment at call-time so the
token is never baked into the module-level state.
"""

from __future__ import annotations

import os

from github import Github, GithubException
from langchain_core.tools import tool


def _get_github_client() -> Github:
    """Return an authenticated PyGithub client using GITHUB_TOKEN."""
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        raise EnvironmentError("GITHUB_TOKEN is not set in the environment.")
    return Github(token)


# --------------------------------------------------------------------------- #
# Tool 1 – list_github_repos                                                   #
# --------------------------------------------------------------------------- #
@tool
def list_github_repos(query: str = "") -> str:
    """
    List GitHub repositories accessible to the authenticated user.

    If `query` is provided, only repos whose name contains the query string
    (case-insensitive) are returned.  Returns a newline-separated list of
    'owner/repo-name' strings (max 20 repos to keep the LLM response short).

    Args:
        query: Optional substring to filter repository names.

    Returns:
        Newline-separated list of full repository names.
    """
    g = _get_github_client()
    user = g.get_user()

    # Fetch all repos the authenticated user can access (own + collaborator).
    repos = list(user.get_repos())

    # Apply optional name filter and cap at 20 results.
    if query:
        repos = [r for r in repos if query.lower() in r.name.lower()]
    repos = repos[:20]

    if not repos:
        return f"No repositories found matching '{query}'."

    return "\n".join(r.full_name for r in repos)


# --------------------------------------------------------------------------- #
# Tool 2 – create_github_issue                                                 #
# --------------------------------------------------------------------------- #
@tool
def create_github_issue(repo_name: str, title: str, body: str) -> str:
    """
    Create a new GitHub issue in the specified repository.

    Args:
        repo_name: Full repository name in 'owner/repo' format.
        title:     Issue title (shown in the GitHub UI).
        body:      Issue body; supports GitHub-flavoured Markdown.

    Returns:
        A confirmation string containing the issue number and URL.
    """
    g = _get_github_client()
    try:
        repo = g.get_repo(repo_name)
        issue = repo.create_issue(title=title, body=body)
        # Return a machine-readable yet human-friendly confirmation.
        return f"issue_number={issue.number} url={issue.html_url}"
    except GithubException as exc:
        # Surface API errors clearly so the LLM can retry with corrected args.
        return f"ERROR creating issue: {exc.status} – {exc.data}"


# --------------------------------------------------------------------------- #
# Tool 3 – read_github_file                                                    #
# --------------------------------------------------------------------------- #
@tool
def read_github_file(repo_name: str, file_path: str, ref: str = "main") -> str:
    """
    Read the raw text content of a file from a GitHub repository.

    Useful for inspecting CI configs, test files, or source code before
    deciding what Docker command to run.

    Args:
        repo_name: Full repository name in 'owner/repo' format.
        file_path: Path to the file inside the repo, e.g. 'src/app.py'.
        ref:       Branch, tag, or commit SHA to read from (default: 'main').

    Returns:
        The decoded UTF-8 text content of the file, or an error string.
    """
    g = _get_github_client()
    try:
        repo = g.get_repo(repo_name)
        # get_contents returns a ContentFile; .decoded_content gives raw bytes.
        content_file = repo.get_contents(file_path, ref=ref)
        # Handle the case where get_contents returns a list (directory listing).
        if isinstance(content_file, list):
            return f"ERROR: '{file_path}' is a directory, not a file."
        return content_file.decoded_content.decode("utf-8")
    except GithubException as exc:
        return f"ERROR reading file: {exc.status} – {exc.data}"


# --------------------------------------------------------------------------- #
# Tool 4 – open_github_pr                                                      #
# --------------------------------------------------------------------------- #
@tool
def open_github_pr(
    repo_name: str,
    title: str,
    body: str,
    head: str,
    base: str = "main",
) -> str:
    """
    Open a new pull request in the specified GitHub repository.

    Args:
        repo_name: Full repository name in 'owner/repo' format.
        title:     PR title.
        body:      PR description; supports GitHub-flavoured Markdown.
        head:      Source branch containing the changes (e.g. 'feature/x').
        base:      Target branch to merge into (default: 'main').

    Returns:
        A confirmation string with the PR number and URL, or an error.
    """
    g = _get_github_client()
    try:
        repo = g.get_repo(repo_name)
        pr = repo.create_pull(title=title, body=body, head=head, base=base)
        return f"pr_number={pr.number} url={pr.html_url}"
    except GithubException as exc:
        return f"ERROR creating PR: {exc.status} – {exc.data}"
