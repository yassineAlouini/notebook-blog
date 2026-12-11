#!/usr/bin/env python3
"""Build the static blog: convert Kaggle notebooks -> branded HTML + landing index."""
import datetime
import html
import json
import pathlib

import mistune
from pygments import highlight
from pygments.lexers import PythonLexer, BashLexer, get_lexer_by_name
from pygments.formatters import HtmlFormatter
from pygments.style import Style
from pygments.token import (
    Comment, Error, Generic, Keyword, Name, Number, Operator, Punctuation, String,
)
from pygments.util import ClassNotFound

ROOT = pathlib.Path(__file__).parent
SRC  = ROOT / "_src"
POSTS_DIR = ROOT / "posts"
ASSETS = ROOT / "assets"

# ---------------------------------------------------------------- post registry
POSTS = [
    dict(slug="all-the-segmentation-metrics",
         category="Computer Vision",
         title="All the Segmentation Metrics",
         subtitle="A visual catalogue of the metrics that show up in segmentation "
                  "challenges — IoU, Dice, Hausdorff and many more — explained and illustrated.",
         tags=["Computer Vision", "Segmentation", "Metrics"]),
    dict(slug="efficientdet-meets-pytorch-lightning",
         category="Computer Vision",
         title="EfficientDet meets PyTorch Lightning",
         subtitle="Object detection with EfficientDet, wrapped cleanly in a "
                  "PyTorch Lightning training loop.",
         tags=["Object Detection", "PyTorch Lightning", "EfficientDet"]),
    dict(slug="ffmpeg-101",
         category="Video Processing",
         title="FFmpeg 101",
         subtitle="Practical FFmpeg recipes for video and audio preprocessing in ML pipelines.",
         tags=["FFmpeg", "Video", "Tooling"]),
    dict(slug="roberta-meets-tpus",
         category="NLP & LLMs",
         title="RoBERTa meets TPUs",
         subtitle="Training RoBERTa efficiently on TPUs with PyTorch/XLA and Lightning.",
         tags=["NLP", "TPU", "Transformers"]),
]
KAGGLE_USER = "yassinealouini"

# Section order + one-line blurbs for the landing page. Sections with no posts
# are skipped automatically.
SECTION_ORDER = ["Computer Vision", "Video Processing", "NLP & LLMs", "Research"]
SECTION_BLURB = {
    "Computer Vision": "Segmentation, detection, and the metrics that score them.",
    "Video Processing": "Working with video — codecs, frames, and the preprocessing plumbing.",
    "NLP & LLMs": "Language models and how to train them efficiently.",
    "Research": "Deeper dives and paper write-ups — including work-in-progress drafts (WIP).",
}
SECTION_ICONS = {
    "Computer Vision": "vision",
    "Video Processing": "video",
    "NLP & LLMs": "language",
    "Research": "research",
}
# Public URL of the computer-vision book. Set to "#" to render "here" as plain
# (un-linked) text until a public link is available.
BOOK_URL = "https://alouinimohamedyass.gumroad.com/l/computer_vision_with_pytorch"

# posts authored as markdown (rendered through the same pipeline as notebooks).
# `category` may be a string or a list — the card then appears in each section.
MD_POSTS = [
    dict(slug="deep-learning-theory-2026",
         category="Research",
         title="Deep Learning Theory After Roberts, Yaida & Hanin",
         subtitle="Eight advances in feature learning, scaling, compositional depth, "
                  "optimization and singular geometry — with equations, reproducible PyTorch "
                  "experiments and a reading guide through the 2026 frontier.",
         updated_on="2026-12-11",
         tags=["WIP", "Deep Learning Theory", "Feature Learning", "Research"],
         src="_static/deep-learning-theory-2026.md",
         source=("https://arxiv.org/abs/2106.10165", "Read The Principles of Deep Learning Theory"),
         foot='Research overview · literature & experiments updated 11 December 2026 · '),
    dict(slug="lecun-world-models",
         category="Computer Vision",
         title="LeCun's World Models: JEPA, LeJEPA, LeWorldModel & H-JEPA",
         subtitle="A technical walkthrough of the JEPA world-model line — the maths, "
                  "a PyTorch reconstruction, H-JEPA's hierarchy, theory and planning results.",
         updated_on="2026-10-16",
         tags=["WIP", "World Models", "JEPA", "Research"],
         src="_static/lecun-world-models.md",
         source=("https://arxiv.org/abs/2603.19312", "▶ LeWorldModel on arXiv"),
         foot='Research digest compiled from arXiv and press sources · '),
    dict(slug="rmt-deep-learning-series",
         category="Research",
         title="Random Matrices Meet Deep Learning — series roadmap",
         subtitle="The plan for a multi-post series on the unexpected links between "
                  "random matrix theory and deep learning.",
         tags=["WIP", "Random Matrix Theory", "Deep Learning Theory", "Series"],
         src="_static/rmt-deep-learning-series.md",
         foot='Series roadmap (work in progress) · '),
    dict(slug="free-probability-deep-learning",
         category="Research",
         title="Free Probability & Deep Learning (draft)",
         subtitle="Free convolution, limiting spectra, and the Hessian / Jacobian / "
                  "kernel bridges — Post 1 of the RMT × Deep Learning series.",
         tags=["WIP", "Free Probability", "Random Matrix Theory", "Deep Learning Theory"],
         src="_static/free-probability-deep-learning.md",
         foot='Working draft — part of the RMT × Deep Learning series · '),
]

class HighlightRenderer(mistune.HTMLRenderer):
    """Render fenced/indented markdown code blocks with Pygments, matching code cells."""
    def heading(self, text, level, **attrs):
        # The page title owns h1; article headings start at h2.
        return super().heading(text, min(level + 1, 6), **attrs)

    def block_math(self, text):
        # Match the display delimiters configured in MATHJAX below.
        return '<div class="math">\\[\n' + html.escape(text) + '\n\\]</div>\n'

    def block_code(self, code, info=None):
        lang = info.strip().split(None, 1)[0].lower() if info else ""
        try:
            lexer = get_lexer_by_name(lang) if lang else PythonLexer()
        except ClassNotFound:
            lexer = PythonLexer()
        body = highlight(code, lexer, HtmlFormatter(nowrap=True))
        return f'<div class="code-cell"><pre class="highlight"><code>{body}</code></pre></div>'

md = mistune.create_markdown(renderer=HighlightRenderer(escape=False),
                             plugins=["math", "table", "strikethrough", "url"])

def lexer_for(src: str):
    s = src.lstrip()
    if s.startswith("!") or s.startswith("%%bash") or s.startswith("%%sh"):
        return BashLexer()
    return PythonLexer()

def render_markdown_cell(cell) -> str:
    text = "".join(cell["source"])
    # inline notebook attachments (pasted images) as data URIs
    for name, mimes in (cell.get("attachments") or {}).items():
        for mime, data in mimes.items():
            b64 = data if isinstance(data, str) else "".join(data)
            text = text.replace(f"attachment:{name}", f"data:{mime};base64,{b64}")
    return f'<div class="md">{md(text)}</div>'

def render_code_cell(cell) -> str:
    src = "".join(cell["source"]).rstrip("\n")
    if not src.strip():
        return ""
    body = highlight(src, lexer_for(src), HtmlFormatter(nowrap=True))
    parts = [f'<div class="code-cell"><pre class="highlight"><code>{body}</code></pre>']
    # render any text/markdown/image outputs that happen to be saved
    for out in cell.get("outputs", []):
        data = out.get("data", {})
        if "image/png" in data:
            b64 = data["image/png"];  b64 = b64 if isinstance(b64, str) else "".join(b64)
            parts.append(f'<div class="out"><img src="data:image/png;base64,{b64}" alt="Notebook cell output" loading="lazy"></div>')
        elif "text/html" in data:
            parts.append(f'<div class="out">{"".join(data["text/html"])}</div>')
        elif "text/plain" in data:
            parts.append(f'<div class="out"><pre>{html.escape("".join(data["text/plain"]))}</pre></div>')
        elif out.get("output_type") == "stream":
            parts.append(f'<div class="out"><pre>{html.escape("".join(out.get("text", [])))}</pre></div>')
    parts.append("</div>")
    return "\n".join(parts)

def notebook_body(nb_path: pathlib.Path) -> str:
    nb = json.loads(nb_path.read_text())
    chunks = []
    for cell in nb.get("cells", []):
        if cell["cell_type"] == "markdown":
            chunks.append(render_markdown_cell(cell))
        elif cell["cell_type"] == "code":
            chunks.append(render_code_cell(cell))
    return "\n".join(c for c in chunks if c)

# ---------------------------------------------------------------- HTML shells
def site_navigation(is_index):
    current = "page" if is_index else "location"
    return f'''<header class="site-header">
  <a class="site-home" href="/" aria-label="Home — Yassine Alouini">Yassine Alouini</a>
  <nav aria-label="Main navigation"><a href="/">Home</a><a href="/blog/" aria-current="{current}">Blog</a><a href="/sketches/">Sketchbook</a><a href="https://github.com/yassineAlouini">GitHub</a></nav>
</header>'''


def page_shell(title, head_extra, body, rel="../", description=""):
    return f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(description)}">
<link rel="stylesheet" href="{rel}assets/style.css?v=shared-navigation-2">
<link rel="stylesheet" href="{rel}assets/pygments.css">
<link rel="stylesheet" href="/assets/site-navigation.css?v=1">
{head_extra}
</head><body>
<a class="skip-link" href="#main-content">Skip to content</a>
{site_navigation(is_index=rel == "")}
{body}
</body></html>"""

MATHJAX = """<script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]']]},svg:{fontCache:'global'}};</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js" async></script>"""

def tag_span(t):
    # "WIP" gets a distinct badge class regardless of its position in the list.
    cls = "tag tag--wip" if t.strip().lower() == "wip" else "tag"
    return f'<span class="{cls}">{html.escape(t)}</span>'

def write_post(slug, title, subtitle, tags, body_inner, source_html="", note_html="", foot_html="", published_on="", updated_on=""):
    tags_html = "".join(tag_span(t) for t in tags)
    title_html = f'<h1>{html.escape(title)}</h1>'
    if updated_on or published_on:
        date = datetime.date.fromisoformat(updated_on or published_on)
        label = "Updated " if updated_on else ""
        title_html = (f'<div class="post-title-row">{title_html}'
                      f'<time datetime="{date.isoformat()}">{label}{date:%d %B %Y}</time></div>')
    body = f"""
<a class="back" href="/">← Home</a>
<main id="main-content" tabindex="-1">
<article>
  <header class="post-head">
    <div class="tags">{tags_html}</div>
    {title_html}
    <p class="subtitle">{html.escape(subtitle)}</p>
    {source_html}
  </header>
  {note_html}
  <div class="nb">{body_inner}</div>
</article>
</main>
<footer class="post-foot">{foot_html}built {datetime.date.today().isoformat()}</footer>
"""
    out = page_shell(title, MATHJAX, body, rel="../", description=subtitle)
    (POSTS_DIR / f"{slug}.html").write_text(out)
    print("post  ->", POSTS_DIR / f"{slug}.html", f"({len(out)//1024}KB)")

def build_post(p):
    nb_path = SRC / p["slug"] / f"{p['slug']}.ipynb"
    body_inner = notebook_body(nb_path)
    published_on = json.loads(nb_path.read_text()).get("metadata", {}).get("blog_source", {}).get("publication_date", "")
    kaggle = f"https://www.kaggle.com/code/{KAGGLE_USER}/{p['slug']}"
    write_post(p["slug"], p["title"], p["subtitle"], p["tags"], body_inner,
               source_html=f'<p class="source-link"><a href="{kaggle}" target="_blank" rel="noopener">▶ View original on Kaggle</a></p>',
               note_html='<div class="note">Ported from the Kaggle notebook source (narrative + code). '
                         'Cell outputs are not re-executed here — run it on Kaggle for live results.</div>',
               foot_html=f'Ported from <a href="{kaggle}">kaggle.com/code/{KAGGLE_USER}/{p["slug"]}</a> · ',
               published_on=published_on)

def build_md_post(p):
    body_inner = f'<div class="md">{md((ROOT / p["src"]).read_text())}</div>'
    src_html = ""
    if p.get("source"):
        url, label = p["source"]
        src_html = f'<p class="source-link"><a href="{html.escape(url)}" target="_blank" rel="noopener">{html.escape(label)}</a></p>'
    write_post(p["slug"], p["title"], p["subtitle"], p["tags"], body_inner,
               source_html=src_html, foot_html=p.get("foot", ""),
               updated_on=p.get("updated_on", ""))

def card(title, subtitle, tags, href, updated_on=""):
    date_html = ""
    if updated_on:
        date = datetime.date.fromisoformat(updated_on)
        date_html = f'<time datetime="{date.isoformat()}">Updated {date:%d %B %Y}</time>'
    chips = "".join(tag_span(t) for t in tags)
    return f"""<a class="card" href="{html.escape(href)}">
  <div class="tags">{chips}{date_html}</div>
  <h3>{html.escape(title)}</h3>
  <p>{html.escape(subtitle)}</p>
</a>"""

def build_index():
    # gather every item with its category/categories
    items = [dict(title=p["title"], subtitle=p["subtitle"], tags=p["tags"],
                  href=f"posts/{p['slug']}.html", category=p["category"],
                  updated_on=p.get("updated_on", ""))
             for p in POSTS + MD_POSTS]
    def cats(it):
        c = it["category"]
        return c if isinstance(c, list) else [c]
    # group into ordered sections (skip empty ones)
    sections = ""
    topic_links = []
    categories = dict.fromkeys(SECTION_ORDER + [cat for it in items for cat in cats(it)])
    for index, sec in enumerate(categories):
        sec_items = [it for it in items if sec in cats(it)]
        if not sec_items:
            continue
        cards = "".join(card(it["title"], it["subtitle"], it["tags"], it["href"], it["updated_on"])
                        for it in sec_items)
        blurb = SECTION_BLURB.get(sec, "")
        section_id = f"topic-{index + 1}"
        icon = SECTION_ICONS.get(sec)
        icon_html = (
            f'<picture class="section-icon" aria-hidden="true">'
            f'<source srcset="assets/sections/{icon}.gif" media="(prefers-reduced-motion: no-preference)">'
            f'<img src="assets/sections/{icon}.png" width="96" height="64" alt="">'
            '</picture>'
        ) if icon else ""
        topic_links.append(f'<a href="#{section_id}">{html.escape(sec)}</a>')
        sections += (f'<section class="section" aria-labelledby="{section_id}">\n'
                     f'  <h2 class="section-title" id="{section_id}">{icon_html}<span>{html.escape(sec)}</span></h2>\n'
                     + (f'  <p class="section-desc">{html.escape(blurb)}</p>\n' if blurb else "")
                     + f'  <div class="grid">{cards}</div>\n</section>\n')
    book = "here" if BOOK_URL == "#" else f'<a href="{BOOK_URL}">here</a>'
    book_cta = "" if BOOK_URL == "#" else (
        f'<a class="book-link book-cta" href="{BOOK_URL}">'
        '<svg class="book-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M12 6C9 3 5 3 2 4v15c4-1 7-1 10 2 3-3 6-3 10-2V4c-3-1-7-1-10 2Zm0 0v15M5 8c2 0 3 0 4 1M5 12c2 0 3 0 4 1M15 9c1-1 2-1 4-1M15 13c1-1 2-1 4-1"/></svg>Get the book</a>')
    body = f"""
<header class="hero">
  <div class="hero-inner">
    <div class="eyebrow">Yassine Alouini</div>
    <h1>Notebooks &amp; Research</h1>
    <p class="lede">I am a <strong>computer vision expert</strong> — at least on the subset of
    deep-learning image applications. I have written a computer vision book; you can get it {book}.</p>
    <p class="lede bio">Focusing now on some <strong>multi-modal applications</strong>
    (video, text and images, …) and on <strong>LLMs for specific tasks</strong>
    (coding, mathematical reasoning, …).</p>
    {book_cta}
    <nav class="topic-nav" aria-label="Browse by topic">{"".join(topic_links)}</nav>
    <button class="section-animation-toggle" type="button" aria-controls="main-content" hidden>Pause section animations</button>
  </div>
</header>
<main class="grid-wrap" id="main-content" tabindex="-1">
{sections}</main>
<footer class="site-foot">Website generated with assistance from AI agents · {datetime.date.today().isoformat()} ·
sources on <a href="https://www.kaggle.com/{KAGGLE_USER}/code">Kaggle</a></footer>
"""
    out = page_shell("Yassine Alouini — Notebooks & Research", '<script src="assets/section-animations.js" defer></script>', body, rel="",
                     description="Notebooks and research by Yassine Alouini on computer vision, video, language models, and deep learning theory.")
    (ROOT / "index.html").write_text(out)
    print("index ->", ROOT / "index.html")

class OldWebNavyStyle(Style):
    """Restrained syntax theme matching the blog's navy, steel, ochre and slate palette."""
    background_color = "#f1f4f7"
    default_style = "#243447"
    styles = {
        Comment:             "italic #5b6d82",
        Comment.Preproc:     "noitalic #745020",
        Keyword:             "bold #193653",
        Keyword.Type:        "#234f78",
        Operator:            "#465a70",
        Operator.Word:       "bold #193653",
        Punctuation:         "#465a70",
        Name.Builtin:        "#234f78",
        Name.Builtin.Pseudo: "italic #526276",
        Name.Class:          "bold #234f78",
        Name.Function:       "bold #234f78",
        Name.Function.Magic: "bold #234f78",
        Name.Namespace:      "#193653",
        Name.Decorator:      "#8f3428",
        Name.Exception:      "bold #8f3428",
        Name.Tag:            "bold #193653",
        Name.Attribute:      "#745020",
        String:              "#745020",
        String.Doc:          "italic #745020",
        String.Escape:       "bold #8f3428",
        String.Interpol:     "bold #8f3428",
        Number:              "#8f3428",
        Generic.Heading:     "bold #193653",
        Generic.Subheading:  "bold #234f78",
        Generic.Prompt:      "bold #526276",
        Generic.Emph:        "italic",
        Generic.Strong:      "bold",
        Error:               "border:#8f3428",
    }

def write_assets():
    (ASSETS / "pygments.css").write_text(
        HtmlFormatter(style=OldWebNavyStyle).get_style_defs(".highlight")
    )
    print("assets-> pygments.css")

if __name__ == "__main__":
    POSTS_DIR.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    write_assets()
    for p in POSTS:
        build_post(p)
    for p in MD_POSTS:
        build_md_post(p)
    build_index()
    print("done.")
