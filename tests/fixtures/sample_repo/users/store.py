"""In-memory user store."""

import dataclasses

MAX_USERS = 1000


@dataclasses.dataclass
class User:
    id: int
    email: str


class UserStore:
    """Keeps users in a dict keyed by id."""

    def __init__(self):
        self._users = {}

    def add(self, user):
        self._users[user.id] = user

    def get_user_by_id(self, user_id):
        return self._users.get(user_id)


def normalize_email(email):
    # Lowercase and strip whitespace.
    return email.strip().lower()
