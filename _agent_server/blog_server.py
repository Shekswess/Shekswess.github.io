"""Serve the generated blog with Markdown negotiation and a read-only MCP tool."""

import json
import os
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope
from werkzeug.http import parse_accept_header, parse_options_header

HTML = "text/html"
MARKDOWN = "text/markdown"
MCP_PATH = "/api/mcp"
Collection = Literal["posts", "projects", "talks", "papers"]


def preferred_media_type(header: str) -> str | None:
    """Choose between HTML and Markdown using the most specific matching ranges."""
    if not header:
        return HTML

    ranges = []
    for value, quality in parse_accept_header(header):
        media_type, parameters = parse_options_header(value)
        if not parameters or {key: value.lower() for key, value in parameters.items()} == {
            "charset": "utf-8"
        }:
            ranges.append((media_type.lower(), len(parameters), quality))

    preferences = {}
    for offered in (HTML, MARKDOWN):
        specificity = {"*/*": 0, "text/*": 2, offered: 4}
        matches = [
            (specificity[media_range] + parameters, quality)
            for media_range, parameters, quality in ranges
            if media_range in specificity
        ]
        rank, quality = max(matches, default=(-1, 0))
        preferences[offered] = (quality, offered == MARKDOWN and rank >= 4)

    preferred = max(preferences, key=preferences.__getitem__)
    return preferred if preferences[preferred][0] > 0 else None


class BlogFiles(StaticFiles):
    """Serve Jekyll output and keep negotiated error responses at status 404."""

    def __init__(self, directory: Path) -> None:
        super().__init__(directory=directory, html=True)
        self.error_pages = {
            HTML: (directory / "404.html").read_bytes(),
            MARKDOWN: (directory / "404.md").read_bytes(),
        }

    async def get_response(self, path: str, scope: Scope) -> Response:
        """Serve a generated asset or its negotiated variant where available."""
        accept = ",".join(Headers(scope=scope).getlist("accept"))
        if scope["method"] in {"GET", "HEAD"} and path in {".", "index.html"}:
            preferred = preferred_media_type(accept)
            if preferred is None:
                return Response(status_code=406, headers={"Vary": "Accept"})

            homepage = "index.md" if preferred == MARKDOWN else "index.html"
            response = await super().get_response(homepage, scope)
            response.headers.add_vary_header("Accept")
            response.headers["Link"] = '</index.md>; rel="alternate"; type="text/markdown"'
            if preferred == MARKDOWN:
                response.headers["Content-Type"] = "text/markdown; charset=utf-8"
            return response

        response = await super().get_response(path, scope)
        if response.status_code == 404 and not Path(path).suffix and not scope["path"].endswith("/"):
            # GitHub Pages also serves existing flat pages without the .html suffix.
            response = await super().get_response(f"{path}.html", scope)

        if response.status_code == 404:
            media_type = preferred_media_type(accept) or HTML
            return Response(
                self.error_pages[media_type],
                status_code=404,
                media_type=media_type,
                headers={"Vary": "Accept"},
            )

        if path in {"index.md", "404.md"}:
            response.headers["Content-Type"] = "text/markdown; charset=utf-8"
        return response


def create_app() -> Starlette:
    """Build the public ASGI app from a Jekyll build and its serving origin."""
    site_root = Path(os.environ.get("BLOG_SITE_DIR", Path(__file__).resolve().parents[1] / "_site"))
    try:
        catalog = json.loads((site_root / "api/catalog.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Read the generated blog catalog from {site_root}. Run Jekyll first.") from exc

    origin = os.environ.get("BLOG_ORIGIN", "http://127.0.0.1:8000").rstrip("/")
    parsed_origin = urlsplit(origin)
    if (
        parsed_origin.scheme not in {"http", "https"}
        or not parsed_origin.hostname
        or parsed_origin.username
        or parsed_origin.path
        or parsed_origin.query
        or parsed_origin.fragment
    ):
        raise ValueError("BLOG_ORIGIN must be an HTTP(S) origin with no path, query, or credentials.")

    name = "io.github.Shekswess/blog"
    title = "Bojan Jakimovski Blog"
    description = "Find public posts, projects, talks, and papers by title."
    version = "0.1.0"
    server = MCPServer(name, title=title, description=description, version=version)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False))
    def search_catalog(
        collection: Collection,
        query: str = "",
        limit: Annotated[int, Field(ge=1, le=50)] = 10,
    ) -> dict[str, str | list[dict[str, str]]]:
        """Find catalog entries using a case-insensitive substring of their titles."""
        term = query.strip().casefold()
        matches = [entry for entry in catalog[collection] if term in entry["title"].casefold()]
        return {"collection": collection, "results": matches[:limit]}

    app = server.streamable_http_app(
        streamable_http_path=MCP_PATH,
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(
            allowed_hosts=[parsed_origin.netloc], allowed_origins=[origin]
        ),
    )

    async def server_manifest(_: Request) -> JSONResponse:
        return JSONResponse({
            "$schema": "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json",
            "name": name,
            "title": title,
            "description": description,
            "version": version,
            "remotes": [{"type": "streamable-http", "url": f"{origin}{MCP_PATH}"}],
        })

    app.add_route("/server.json", server_manifest)
    app.mount("/", BlogFiles(site_root))
    return app
