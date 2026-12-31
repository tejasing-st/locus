import hashlib


def hash_password(password: str, salt: bytes) -> str:
    """Derive a password hash for storage."""
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100_000).hex()


@staticmethod
def parse_config(path):
    """Load settings from a TOML file on disk."""
    with open(path) as fh:
        return fh.read()


class UserRepository:
    def get_by_email(self, email):
        """Look up a user account by email address."""
        return None

    def deactivate(self, user):
        def _audit():
            log_event("deactivated", user)

        user.active = False
        _audit()


def log_event(kind, user):
    print(kind, user)
