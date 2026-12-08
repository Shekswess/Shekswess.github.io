"""Check HTTP content negotiation and MCP against the generated site."""

import unittest
from unittest.mock import patch

from starlette.testclient import TestClient

from blog_server import MCP_PATH, create_app

ORIGIN = "http://127.0.0.1:8000"
MCP_ACCEPT = {"Accept": "application/json, text/event-stream"}


class BlogServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"BLOG_ORIGIN": ORIGIN}):
            app = create_app()
        cls.client = cls.enterClassContext(TestClient(app, base_url=ORIGIN))

    def test_homepage_accept_negotiation(self):
        for accept, expected in (
            ("text/html", "text/html"),
            ("*/*", "text/html"),
            ("text/markdown", "text/markdown"),
            ("text/html, text/markdown", "text/markdown"),
            ("text/markdown;q=0.3, text/html;q=0.9", "text/html"),
            ("text/markdown;q=0, text/*", "text/html"),
            ("text/markdown; charset=utf-8", "text/markdown"),
            ("text/markdown; charset=utf-8;q=0.1, text/markdown, text/html;q=0.5", "text/html"),
        ):
            with self.subTest(accept=accept):
                response = self.client.get("/", headers={"Accept": accept})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["Content-Type"], f"{expected}; charset=utf-8")
                self.assertIn("accept", response.headers["Vary"].lower())
                self.assertIn('type="text/markdown"', response.headers["Link"])
                prefix = "# Bojan Jakimovski" if expected == "text/markdown" else "<!DOCTYPE html>"
                self.assertTrue(response.text.startswith(prefix))
        response = self.client.get("/", headers={"Accept": "application/json"})
        self.assertEqual(response.status_code, 406)
        self.assertIn("accept", response.headers["Vary"].lower())

    def test_missing_paths_keep_404_for_both_representations(self):
        for accept, prefix in (("text/markdown", "# Page not found"), ("text/html", "<!DOCTYPE html>")):
            with self.subTest(accept=accept):
                headers = {"Accept": accept, "Range": "bytes=0-3"}
                response = self.client.get("/__missing", headers=headers)
                self.assertEqual(response.status_code, 404)
                self.assertEqual(response.headers["Content-Type"], f"{accept}; charset=utf-8")
                self.assertIn("accept", response.headers["Vary"].lower())
                self.assertIn("/sitemap.xml", response.text)
                self.assertGreater(len(response.text), 20)
                self.assertTrue(response.text.startswith(prefix))
                head = self.client.head("/__missing", headers=headers)
                self.assertEqual(head.status_code, 404)
                self.assertEqual(head.headers["Content-Type"], response.headers["Content-Type"])
                self.assertEqual(head.content, b"")
        homepage = self.client.head("/", headers={"Accept": "text/markdown"})
        self.assertEqual(homepage.status_code, 200)
        self.assertEqual(homepage.headers["Content-Type"], "text/markdown; charset=utf-8")
        self.assertEqual(homepage.content, b"")

    def test_public_assets_have_expected_media_types(self):
        for route, expected in (
            ("/index.md", "text/markdown"),
            ("/404.md", "text/markdown"),
            ("/404.html", "text/html"),
            ("/llms.txt", "text/plain"),
            ("/robots.txt", "text/plain"),
            ("/sitemap.xml", "application/xml"),
            ("/api/catalog.json", "application/json"),
            ("/about", "text/html"),
            ("/contact", "text/html"),
            ("/privacy", "text/html"),
            ("/api/", "text/html"),
            ("/mcp/", "text/html"),
            ("/archive", "text/html"),
        ):
            with self.subTest(route=route):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["Content-Type"].split(";", 1)[0], expected)
                self.assertTrue(response.content)

    def test_legacy_mcp_handshake_and_tool_listing(self):
        response = self.client.post(MCP_PATH, headers=MCP_ACCEPT, json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "clientInfo": {"name": "blog-tests", "version": "1"},
                "capabilities": {},
            },
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["result"]["protocolVersion"], "2025-11-25")
        self.assertNotIn("Mcp-Session-Id", response.headers)

        response = self.client.post(
            MCP_PATH,
            headers={**MCP_ACCEPT, "MCP-Protocol-Version": "2025-11-25"},
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )
        self.assertEqual(response.status_code, 200)
        tool, = response.json()["result"]["tools"]
        self.assertEqual(tool["name"], "search_catalog")
        self.assertTrue(tool["annotations"]["readOnlyHint"])

    def modern_request(self, method, arguments=None):
        headers = {**MCP_ACCEPT, "MCP-Protocol-Version": "2026-07-28", "Mcp-Method": method}
        params = {"_meta": {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": {"name": "blog-tests", "version": "1"},
        }}
        if arguments is not None:
            headers["Mcp-Name"] = "search_catalog"
            params.update(name="search_catalog", arguments=arguments)
        return self.client.post(MCP_PATH, headers=headers, json={
            "jsonrpc": "2.0", "id": 1, "method": method, "params": params,
        })

    def test_current_mcp_discovery_and_search(self):
        manifest = self.client.get("/server.json")
        self.assertEqual(manifest.status_code, 200)
        self.assertEqual(manifest.json()["remotes"], [{"type": "streamable-http", "url": ORIGIN + MCP_PATH}])
        response = self.modern_request("server/discover")
        self.assertEqual(response.status_code, 200)
        self.assertIn("2026-07-28", response.json()["result"]["supportedVersions"])
        self.assertNotIn("Mcp-Session-Id", response.headers)

        catalog = self.client.get("/api/catalog.json").json()
        query = catalog["posts"][0]["title"].lower()
        for arguments, expected in (
            ({"collection": "posts", "query": query, "limit": 1}, [catalog["posts"][0]]),
            ({"collection": "papers", "limit": 2}, catalog["papers"][:2]),
            ({"collection": "projects", "query": "orc-no-such-entry"}, []),
        ):
            with self.subTest(arguments=arguments):
                response = self.modern_request("tools/call", arguments)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["result"]["structuredContent"]["results"], expected)

        response = self.modern_request("tools/call", {"collection": "posts", "limit": 0})
        self.assertTrue(response.json()["result"]["isError"])

    def test_mcp_origin_validation(self):
        response = self.client.post(
            MCP_PATH,
            headers={**MCP_ACCEPT, "Origin": "https://other.example"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        self.assertEqual(response.status_code, 403)
