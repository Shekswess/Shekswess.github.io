# Personal Blogpost Website

This is my personal blog, built with Jekyll and published on GitHub Pages.

## Prerequisites

- [Ruby](https://www.ruby-lang.org/en/documentation/installation/)
- [Jekyll](https://jekyllrb.com/docs/installation/)
- [Bundler](https://bundler.io/)
- [Node.js](https://nodejs.org/)

## Usage    

For more details, please check the [official template repository](https://github.com/riggraz/no-style-please/tree/master)

## Agent serving

The normal GitHub Pages build publishes the [agent guide](https://shekswess.github.io/llms.txt), [sitemap](https://shekswess.github.io/sitemap.xml), [Blog API docs](https://shekswess.github.io/api/), and [JSON catalog](https://shekswess.github.io/api/catalog.json). It also includes standalone Markdown files and a custom HTML 404. GitHub Pages is static, so the same-URL Markdown responses and the Streamable HTTP MCP endpoint require the companion ASGI service.

From the repository root, build and test the site with:

```sh
TZ=UTC JEKYLL_ENV=production bundle exec jekyll build
uv run --directory _agent_server --locked python -m unittest -v
```

Run the companion service on loopback with:

```sh
uv run --directory _agent_server --locked uvicorn blog_server:create_app --factory
```

The service uses the generated `_site` directory. Set `BLOG_SITE_DIR` to an absolute path to use a different build. The following requests verify both the response headers and bodies:

```sh
curl -sS -L -i -H 'Accept: text/markdown' http://127.0.0.1:8000/__missing
curl -sS -L -i -H 'Accept: text/markdown' http://127.0.0.1:8000/
curl -sS -L -i -H 'Accept: text/html' http://127.0.0.1:8000/
curl -fsS http://127.0.0.1:8000/server.json
```

Point a Streamable HTTP MCP client at `http://127.0.0.1:8000/api/mcp`. The manifest at `/server.json` follows the [MCP Registry format](https://modelcontextprotocol.io/registry/remote-servers).

For a public deployment, use a domain you control and a host or reverse proxy that can run ASGI. Build Jekyll with that domain as `url`, set `BLOG_ORIGIN` to the same HTTPS origin, and preserve the original `Host` header and the `Accept` and `Vary` headers through the proxy. Update the privacy page with the hosting provider. GitHub controls `shekswess.github.io`; adding this service does not change that hostname’s behavior. Publish to the MCP Registry only after the endpoint is public and you have verified the GitHub namespace.

## Typography

The site serves Latin WOFF2 files from `assets/fonts/` with their original licenses.
The files match Panta Rhei Labs and come from the following Fontsource packages.

- Inter variable weight from `@fontsource-variable/inter@5.3.1`
- Source Serif 4 standard variable from `@fontsource-variable/source-serif-4@5.3.2`
- IBM Plex Mono regular from `@fontsource/ibm-plex-mono@5.3.2`

## License

This work is published under the [MIT License](LICENSE).
