---
layout: page
title: Bojan Jakimovski Blog MCP Server
description: Streamable HTTP MCP tools for finding articles, talks, papers, and projects in Bojan Jakimovski’s blog catalog.
permalink: /mcp/
last_modified_at: 2026-12-08
---

The Blog MCP server exposes the [public blog catalog]({{ '/api/' | relative_url }}) as a read-only tool. Use it to find article titles, video recordings, paper citations, or repositories. Results contain links to the source so you can check their context.

## Connect

Choose Streamable HTTP in your MCP client and set its endpoint to `/api/mcp` on a host running the companion server. The GitHub Pages deployment serves the [JSON catalog]({{ '/api/catalog.json' | relative_url }}) directly. To run the MCP service yourself, follow the [setup instructions](https://github.com/Shekswess/Shekswess.github.io#agent-serving).

## Tool

`search_catalog` accepts `collection` (`posts`, `projects`, `talks`, or `papers`), an optional case-insensitive title substring `query`, and an optional `limit` from 1 to 50 (default 10). For example, `{"collection":"posts","query":"Trainium","limit":5}` finds matching articles. An empty query lists the first entries in the collection.
