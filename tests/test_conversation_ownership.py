"""Who may act on a conversation in the web app.

The desktop app's conversation_db treats every conversation in its local
database as the user's own, so its caller_owns() says yes to anyone with a
key. The web app has many users: only the owner may rename, delete or
re-share a conversation, a collaborator (joined from a shared link) may
export it, and nobody else may do either.
"""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from WebUI import conversation_db as cdb  # noqa: E402


class WebOwnership(unittest.TestCase):

    def setUp(self):
        self._orig_db = cdb.DB_PATH
        self.tmp = tempfile.mkdtemp()
        cdb.DB_PATH = os.path.join(self.tmp, "conversations.db")
        cdb.init_db()
        self.convo = cdb.create_conversation("Mine", user_id="owner")
        cdb.add_collaborator(self.convo["id"], "friend")

    def tearDown(self):
        cdb.DB_PATH = self._orig_db
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_only_the_owner_owns_it(self):
        convo = cdb.get_conversation(self.convo["id"])
        self.assertTrue(cdb.caller_owns(convo, "owner"))
        self.assertFalse(cdb.caller_owns(convo, "friend"))
        self.assertFalse(cdb.caller_owns(convo, "stranger"))
        self.assertFalse(cdb.caller_owns(convo, None))
        self.assertFalse(cdb.caller_owns(None, "owner"))

    def test_collaborators_are_known(self):
        self.assertTrue(cdb.is_collaborator(self.convo["id"], "friend"))
        self.assertFalse(cdb.is_collaborator(self.convo["id"], "stranger"))
        self.assertFalse(cdb.is_collaborator(self.convo["id"], None))

    def test_the_list_is_still_per_user(self):
        cdb.create_conversation("Someone else's", user_id="stranger")
        titles = {c["title"] for c in cdb.list_conversations(user_id="owner")}
        self.assertEqual(titles, {"Mine"})


if __name__ == "__main__":
    unittest.main()
