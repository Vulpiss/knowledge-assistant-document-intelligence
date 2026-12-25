import unittest
from secrets import token_urlsafe
from unittest.mock import patch

from app.interfaces import desktop_access


class DesktopAccessTests(unittest.TestCase):
    def test_only_the_launch_link_authorizes_a_new_browser_session(self):
        token = token_urlsafe(32)
        with patch.object(desktop_access, "_access_token", token):
            self.assertFalse(desktop_access.authorize_session({}, {}))
            self.assertFalse(
                desktop_access.authorize_session({desktop_access.ACCESS_PARAMETER: "invalid"}, {})
            )
            query = {desktop_access.ACCESS_PARAMETER: token}
            session = {}
            self.assertTrue(desktop_access.authorize_session(query, session))
            self.assertEqual(query, {})
            self.assertTrue(desktop_access.authorize_session({}, session))
            self.assertFalse(desktop_access.authorize_session({}, {}))

    def test_independent_web_process_denies_private_access(self):
        with patch.object(desktop_access, "_access_token", None):
            self.assertFalse(
                desktop_access.authorize_session({desktop_access.ACCESS_PARAMETER: "invalid"}, {})
            )
