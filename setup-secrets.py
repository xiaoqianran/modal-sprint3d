"""Upload only Cloudflare deployment credentials to a dedicated Modal Secret."""
import argparse
import re
from pathlib import Path

KEYS = ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN")
SECRET_NAME = "cloudflare-workers"


def read_credentials(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in KEYS:
            if key in values:
                raise ValueError(f"Duplicate key: {key}")
            values[key] = value.strip()
    for key in KEYS:
        if not values.get(key):
            raise ValueError(f"Missing required key: {key}")
    if not re.fullmatch(r"[0-9a-fA-F]{32}", values[KEYS[0]]):
        raise ValueError("Invalid CLOUDFLARE_ACCOUNT_ID")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", values[KEYS[1]]):
        raise ValueError("Invalid CLOUDFLARE_API_TOKEN format")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", help="Modal environment; defaults to active profile")
    parser.add_argument("--force", action="store_true", help="Compatibility option; update is now the default")
    parser.add_argument("--check", action="store_true", help="Validate local configuration only")
    args = parser.parse_args()
    try:
        values = read_credentials(Path(__file__).resolve().with_name(".env"))
    except (OSError, ValueError) as exc:
        print(f"Configuration error: {exc}")
        return 1
    if args.check:
        print("Local configuration valid; no remote changes.")
        return 0
    import modal
    from modal.exception import AlreadyExistsError
    try:
        try:
            modal.Secret.objects.create(SECRET_NAME, values, environment_name=args.env)
            action = "created"
        except AlreadyExistsError:
            modal.Secret.from_name(SECRET_NAME, environment_name=args.env).update(values)
            action = "updated"
    except Exception as exc:
        print(f"Modal secret setup failed ({type(exc).__name__}). Check authentication, environment and permissions.")
        return 1
    print(f"Modal secret {action}: {SECRET_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
