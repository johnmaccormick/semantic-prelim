import csv
import json
import subprocess
import sys
from pathlib import Path

# --- Configuration ---
ORG = "dickinson-comp364-fall2026"
ASSIGNMENT = "hw6"
TEMPLATE_REPO = f"{ORG}/{ASSIGNMENT}"
CSV_FILE = Path(
    r"C:\Users\jmac\OneDrive - Dickinson College\repository\courses\ai\students-github.csv"
)


def run_gh(args: list[str]) -> tuple[bool, str]:
    """Runs a gh CLI command and returns (success_flag, output_stdout_or_stderr)."""
    cmd = ["gh"] + args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        return True, result.stdout.strip()
    return False, result.stderr.strip()


def find_github_user_by_email(email: str) -> str | None:
    """Queries GitHub's Search API for a user account linked to the given email."""
    if not email:
        return None

    # Omit leading slash for MSYS/Git Bash compatibility
    endpoint = f"search/users?q={email}+in:email"
    success, output = run_gh(["api", endpoint])

    if success and output:
        try:
            data = json.loads(output)
            items = data.get("items", [])
            if items:
                return items[0].get("login")
        except json.JSONDecodeError:
            pass
    return None


def find_pending_invitation_ids(full_repo: str, username: str) -> list[int]:
    """Returns IDs of pending (unexpired, unaccepted) invitations for username."""
    success, output = run_gh(
        ["api", "--paginate", f"repos/{full_repo}/invitations?per_page=100"]
    )
    if not success or not output:
        return []
    try:
        invites = json.loads(output)
    except json.JSONDecodeError:
        return []
    return [
        inv["id"]
        for inv in invites
        if (inv.get("invitee") or {}).get("login", "").lower() == username.lower()
    ]


def main():
    if not CSV_FILE.exists():
        print(f"Error: CSV file not found at {CSV_FILE}")
        sys.exit(1)

    print(f"Starting repository provisioning for assignment: {ASSIGNMENT}\n")

    missing_handles = []

    with open(CSV_FILE, mode="r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)

        for row in reader:
            if not row or not any(row):
                continue  # Skip empty lines

            # Clean whitespace/carriage returns
            row = [cell.strip() for cell in row]

            # Detect and skip header row if present
            if row[0].lower() in ["student_id", "id", "name"]:
                continue

            student_id = row[0]
            email = row[1] if len(row) > 1 else ""
            github_username = row[2] if len(row) > 2 else ""

            repo_name = f"{ASSIGNMENT}-{student_id}"
            full_repo = f"{ORG}/{repo_name}"

            print("=" * 60)
            print(f"Processing Student: {student_id}")

            # 1. Create the repository from template (skip if it already exists)
            exists, _ = run_gh(["api", f"repos/{full_repo}"])
            if exists:
                print(f"  --> Repo {full_repo} already exists; skipping creation.")
            else:
                print(f"  --> Creating repo {full_repo}...")
                created, err = run_gh(
                    [
                        "repo",
                        "create",
                        full_repo,
                        "--private",
                        "--template",
                        TEMPLATE_REPO,
                    ]
                )
                if not created:
                    print(f"  [!] Failed to create repo: {err}")
                    continue

            # 2. Resolve GitHub Username if not explicitly provided
            resolved_user = github_username
            if not resolved_user and email:
                print(f"  --> Searching GitHub for account matching {email}...")
                resolved_user = find_github_user_by_email(email)

            # 3. Add Collaborator or Flag for Follow-up
            if resolved_user:
                # Already accepted: nothing to do (204 from this endpoint)
                is_collab, _ = run_gh(
                    ["api", f"repos/{full_repo}/collaborators/{resolved_user}"]
                )
                if is_collab:
                    print(f"  [✓] '{resolved_user}' is already a collaborator.")
                    continue

                # Cancel any still-pending invite so the new one gets a fresh
                # 7-day expiry (expired invites are not listed and need no cleanup).
                for inv_id in find_pending_invitation_ids(full_repo, resolved_user):
                    print(f"  --> Cancelling pending invitation {inv_id}...")
                    run_gh(
                        ["api", "-X", "DELETE", f"repos/{full_repo}/invitations/{inv_id}"]
                    )

                print(f"  --> Inviting user '{resolved_user}' as collaborator...")
                invited, inv_err = run_gh(
                    [
                        "api",
                        "-X",
                        "PUT",
                        f"repos/{full_repo}/collaborators/{resolved_user}",
                        "-f",
                        "permission=push",
                    ]
                )
                if invited:
                    print(f"  [✓] Successfully provisioned and invited '{resolved_user}'.")
                else:
                    print(f"  [!] Failed to invite '{resolved_user}': {inv_err}")
            else:
                print(f"  [?] Could not resolve GitHub handle for email: '{email}'.")
                print("      Repo was created, but student needs to be invited manually later.")
                missing_handles.append((student_id, email))

    # --- Summary Report ---
    print("\n" + "=" * 60)
    print("PROVISIONING SUMMARY")
    print("=" * 60)
    if missing_handles:
        print("The following students' repos were created, but require their GitHub handles:")
        for sid, em in missing_handles:
            print(f"  - Student ID: {sid} | Email: {em}")
    else:
        print("All student repositories provisioned and invited successfully!")


if __name__ == "__main__":
    main()
