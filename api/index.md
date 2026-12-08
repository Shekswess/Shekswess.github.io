---
layout: page
title: Blog API
description: Read-only API for the public posts, talks, papers, and open-source projects on Bojan Jakimovski’s personal site.
permalink: /api/
last_modified_at: 2026-12-08
---

Use the Blog API to look up a post, a recorded talk, a paper, or a repository from [Bojan Jakimovski’s personal site]({{ '/' | relative_url }}). The catalog is generated from the same content as the [post archive]({{ '/archive.html' | relative_url }}), [talks]({{ '/talks.html' | relative_url }}), and [papers]({{ '/papers.html' | relative_url }}). It is public, read-only, and requires no credentials.

## Get the catalog

Request [`GET /api/catalog.json`]({{ '/api/catalog.json' | relative_url }}) for a JSON object with `version` (currently `1`) and four arrays. Filter the arrays in your client.

```sh
curl -fsS '{{ '/api/catalog.json' | absolute_url }}' |
  jq -r '.posts[] | select(.title | test("Trainium"; "i")) | [.title, .canonical_url] | @tsv'
```

Every entry has a `title` and an absolute `url`. Posts also have a `date` (YYYY-MM-DD, UTC) and a `canonical_url`. Use the canonical URL when citing a post, especially if the original was published elsewhere. Projects, talks, and papers link to the repository, recording, or publication entry directly.

## For agents

The [agent guide]({{ '/llms.txt' | relative_url }}) explains where to start and when to use the catalog. See the [Blog MCP server documentation]({{ '/mcp/' | relative_url }}) for Streamable HTTP on deployments that run the companion server. The [source repository](https://github.com/Shekswess/Shekswess.github.io) contains the site and its build instructions.
