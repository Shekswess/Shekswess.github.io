"""Check public discovery resources generated for either hosting option."""

import json
import os
import re
import unittest
import xml.etree.ElementTree as ET
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

SITE = Path(os.environ.get("BLOG_SITE_DIR", Path(__file__).resolve().parents[1] / "_site"))


class Page(HTMLParser):
    def __init__(self, source: str) -> None:
        super().__init__()
        self.links = []
        self.metadata = {}
        self.language = None
        self.structured_data = []
        self.text = []
        self.navigation_links = {}
        self.navigation = None
        self.section = None
        self.section_links = {}
        self.section_icons = {}
        self.post_links = []
        self.covers = []
        self.in_main = False
        self.in_json_ld = False
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag in {"a", "link"}:
            self.links.append(attributes)
            if "post-list-link" in attributes.get("class", "").split():
                self.post_links.append(attributes["href"])
            if tag == "a" and self.section:
                self.section_links[self.section].append(attributes.get("href"))
            if tag == "a" and self.navigation:
                self.navigation_links[self.navigation].append(attributes.get("href"))
        elif tag == "nav":
            self.navigation = attributes.get("aria-label") or attributes.get("aria-labelledby")
            if self.navigation:
                self.navigation_links[self.navigation] = []
        elif tag == "section" and self.in_main:
            self.section = attributes.get("id")
            if self.section:
                self.section_links[self.section] = []
                self.section_icons[self.section] = []
        elif tag == "use" and self.section:
            self.section_icons[self.section].append(attributes.get("href"))
        elif tag == "img" and "post-cover" in attributes.get("class", "").split():
            self.covers.append(attributes)
        elif tag == "html":
            self.language = attributes.get("lang")
        elif tag == "meta":
            key = attributes.get("property") or attributes.get("name")
            self.metadata[key] = attributes.get("content")
        elif tag == "main":
            self.in_main = True
        elif tag == "script":
            self.in_json_ld = attributes.get("type") == "application/ld+json"

    def handle_endtag(self, tag):
        if tag == "main":
            self.in_main = False
        elif tag == "script":
            self.in_json_ld = False
        elif tag == "nav":
            self.navigation = None
        elif tag == "section":
            self.section = None

    def handle_data(self, data):
        if self.in_main:
            self.text.append(data)
        if self.in_json_ld:
            self.structured_data.append(json.loads(data))

    def link(self, relationship):
        return next(
            (link.get("href") for link in self.links if link.get("rel") == relationship),
            None,
        )


class GeneratedSiteTests(unittest.TestCase):
    def setUp(self):
        self.home = self.page("index.html")
        self.origin = urlsplit(self.home.link("canonical")).netloc

    @staticmethod
    def page(path):
        return Page((SITE / path).read_text(encoding="utf-8"))

    def assert_local_url_exists(self, url):
        parsed = urlsplit(url)
        self.assertEqual(parsed.netloc, self.origin)
        path = SITE / unquote(parsed.path).lstrip("/")
        self.assertTrue(
            path.is_file() or (path / "index.html").is_file() or path.with_suffix(".html").is_file(),
            url,
        )

    def test_homepage_metadata(self):
        self.assertEqual(self.home.language, "en")
        self.assert_local_url_exists(self.home.link("canonical"))
        self.assertEqual(self.home.metadata["og:type"], "website")
        self.assertEqual(urlsplit(self.home.metadata["og:image"]).scheme, "https")
        person = next(item for item in self.home.structured_data if item.get("@type") == "Person")
        self.assertEqual(person["url"], self.home.link("canonical"))
        self.assertTrue(person["description"].strip())
        self.assertIn("https://github.com/Shekswess", person["sameAs"])
        self.assertTrue(any(link.get("type") == "text/markdown" for link in self.home.links))

    def test_pages_reference_the_stylesheet_for_this_build(self):
        stylesheet_urls = []
        for filename in ("index.html", "archive.html", "about.html"):
            with self.subTest(filename=filename):
                stylesheet_url, = (
                    urlsplit(link["href"])
                    for link in self.page(filename).links
                    if link.get("rel") == "stylesheet" and urlsplit(link["href"]).path == "/assets/css/main.css"
                )
                version, = parse_qs(stylesheet_url.query)["v"]
                self.assertRegex(version, r"^\d+$")
                stylesheet_urls.append(stylesheet_url)
        self.assertEqual(len(set(stylesheet_urls)), 1)
        self.assertIn(".home-grid", (SITE / "assets/css/main.css").read_text(encoding="utf-8"))

    def test_markdown_variants_and_agent_guide(self):
        for filename, heading in (
            ("index.md", "# Bojan Jakimovski"),
            ("404.md", "# Page not found"),
            ("llms.txt", "# Bojan Jakimovski"),
        ):
            with self.subTest(filename=filename):
                text = (SITE / filename).read_text(encoding="utf-8")
                self.assertTrue(text.startswith(heading + "\n"))
                self.assertGreater(len(text.split("\n\n")[1]), 20)
                self.assertIn("/sitemap.xml", text)
                self.assertNotIn("<html", text.lower())
                links = re.findall(r"\]\((https://[^)]+)\)", text)
                for url in links:
                    if urlsplit(url).netloc == self.origin:
                        self.assert_local_url_exists(url)
        guide = (SITE / "llms.txt").read_text(encoding="utf-8")
        self.assertIn("### When to use this site", guide)
        self.assertIn("GET request to the JSON catalog", guide)
        self.assertEqual(self.page("404.html").metadata["robots"], "noindex")

    def test_sitemap_lists_all_local_indexable_pages(self):
        namespace = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
        sitemap = SITE / "sitemap.xml"
        self.assertLess(sitemap.stat().st_size, 50 * 1024 * 1024)
        root = ET.parse(sitemap).getroot()
        self.assertEqual(root.tag, namespace + "urlset")
        urls = []
        for entry in root:
            url = entry.findtext(namespace + "loc")
            self.assert_local_url_exists(url)
            date.fromisoformat(entry.findtext(namespace + "lastmod"))
            urls.append(url)
        self.assertEqual(len(urls), len(set(urls)))

        indexable = set()
        for path in SITE.rglob("*.html"):
            page = self.page(path.relative_to(SITE))
            canonical = page.link("canonical")
            if canonical and urlsplit(canonical).netloc == self.origin and page.metadata.get("robots") != "noindex":
                indexable.add(canonical)
        self.assertEqual(set(urls), indexable)
        robots = (SITE / "robots.txt").read_text(encoding="utf-8")
        self.assertIn(f"Sitemap: https://{self.origin}/sitemap.xml", robots)

    def test_catalog_matches_public_pages(self):
        catalog = json.loads((SITE / "api/catalog.json").read_bytes())
        self.assertEqual(catalog["version"], 1)
        for entry in catalog["posts"]:
            self.assert_local_url_exists(entry["url"])
            date.fromisoformat(entry["date"])
            self.assertEqual(urlsplit(entry["canonical_url"]).scheme, "https")
        for collection, page_path in (
            ("posts", "archive.html"),
            ("projects", "projects.html"),
            ("talks", "talks.html"),
            ("papers", "papers.html"),
        ):
            with self.subTest(collection=collection):
                self.assertTrue(catalog[collection])
                hrefs = {link.get("href") for link in self.page(page_path).links}
                for entry in catalog[collection]:
                    self.assertTrue(entry["title"].strip())
                    url = entry["url"] if collection != "posts" else urlsplit(entry["url"]).path
                    self.assertIn(url, hrefs)

    def test_public_information_pages_are_linked_and_substantive(self):
        hrefs = self.home.navigation_links["Main navigation"] + self.home.navigation_links["Site information"]
        profiles = self.home.navigation_links["profiles-heading"]
        for route, filename in (
            ("/about.html", "about.html"),
            ("/privacy/", "privacy/index.html"),
            ("/api/", "api/index.html"),
        ):
            with self.subTest(route=route):
                self.assertIn(route, hrefs)
                self.assertNotIn(route, profiles)
                self.assertGreaterEqual(len(" ".join(" ".join(self.page(filename).text).split())), 500)
        self.assertIn("Blog API", self.page("api/index.html").text)
        self.assertIn("Bojan Jakimovski Blog MCP Server", self.page("mcp/index.html").text)

    def test_contact_is_linked_from_about(self):
        route = "/contact/"
        self.assertNotIn(route, self.home.navigation_links["Main navigation"])
        self.assertNotIn(route, self.home.navigation_links["profiles-heading"])
        self.assertIn(route, {link.get("href") for link in self.page("about.html").links})
        contact_text = " ".join(" ".join(self.page("contact/index.html").text).split())
        self.assertGreaterEqual(len(contact_text), 500)

    def test_navigation_and_recent_posts(self) -> None:
        catalog = json.loads((SITE / "api/catalog.json").read_bytes())
        posts = [urlsplit(post["url"]).path for post in catalog["posts"]]
        self.assertEqual(self.home.post_links, posts[:3])
        self.assertEqual(self.page("archive.html").post_links, posts)
        for filename in ("index.html", "archive.html", "about.html", posts[0].lstrip("/")):
            with self.subTest(filename=filename):
                nav = self.page(filename).navigation_links
                self.assertEqual(nav["Main navigation"], ["/", "/archive.html", "/about.html"])
                self.assertEqual(
                    nav["Site information"],
                    ["https://github.com/Shekswess", "/contact/", "/privacy/", "/api/", "/feed.xml"],
                )

    def test_homepage_groups_background_then_three_recent_entries_per_collection(self) -> None:
        self.assertEqual(
            list(self.home.section_links),
            ["about", "research-interests", "posts", "talks", "open-source-projects", "papers", "profiles"],
        )
        catalog = json.loads((SITE / "api/catalog.json").read_bytes())
        for section, key, archive in (
            ("posts", "posts", "/archive.html"),
            ("talks", "talks", "/talks.html"),
            ("open-source-projects", "projects", "/projects.html"),
            ("papers", "papers", "/papers.html"),
        ):
            with self.subTest(section=section):
                urls = [entry["url"] for entry in catalog[key][:3]]
                if key == "posts":
                    urls = [urlsplit(url).path for url in urls]
                self.assertEqual(self.home.section_links[section], [archive, *urls])

    def test_homepage_section_and_profile_icons(self) -> None:
        expected = {
            "about": ["background"],
            "research-interests": ["flask"],
            "posts": ["document"],
            "talks": ["microphone"],
            "open-source-projects": ["code"],
            "papers": ["papers"],
            "profiles": ["linkedin", "x", "github", "huggingface", "researchgate", "medium", "email"],
        }
        for section, icons in expected.items():
            sprite = "profiles" if section == "profiles" else "sections"
            path = f"assets/icons/{sprite}.svg"
            symbols = {symbol.attrib["id"] for symbol in ET.parse(SITE / path).getroot()}
            with self.subTest(section=section):
                self.assertTrue(set(icons) <= symbols)
                self.assertEqual(self.home.section_icons[section], [f"/{path}#{icon}" for icon in icons])
        profiles = self.home.navigation_links["profiles-heading"]
        self.assertEqual(
            [urlsplit(url).hostname for url in profiles],
            ["www.linkedin.com", "x.com", "github.com", "huggingface.co", "www.researchgate.net", "medium.com", None],
        )
        self.assertTrue(profiles[-1].startswith("mailto:"))

    def test_inline_article_covers_and_attribution(self) -> None:
        for filename, author in (
            ("four-hours-to-frontier.html", "Tiago Gonçalves"),
            ("when-are-nims-faster.html", "Jelena Pejovic Simeunovic"),
        ):
            with self.subTest(filename=filename):
                page = self.page(filename)
                cover, = page.covers
                self.assertTrue(cover["alt"])
                self.assertTrue((SITE / cover["src"].lstrip("/")).is_file())
                self.assertIn(author, " ".join(page.text))
                self.assertIn(page.link("canonical"), {link.get("href") for link in page.links if "rel" not in link})
