"""Resolve repository Markdown links for the HTML documentation."""

from pathlib import Path
from urllib.parse import urlsplit

from docutils import nodes

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/Baosight-xVue/BaoIAD"


def resolve_links(app, doctree, docname):
    source = Path(app.srcdir)
    for ref in doctree.findall(nodes.reference):
        url = urlsplit(ref.get("refuri", ""))
        if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
            continue
        target = (source / docname).parent.joinpath(url.path).resolve()
        if not target.is_relative_to(ROOT) or not target.exists():
            continue
        if target.is_relative_to(source) and target.suffix in {".md", ".rst"}:
            page = target.relative_to(source).with_suffix("").as_posix()
            if page in app.env.found_docs:
                uri = app.builder.get_relative_uri(docname, page)
                ref["refuri"] = url._replace(path=uri).geturl()
                continue
        kind = "tree" if target.is_dir() else "blob"
        path = target.relative_to(ROOT).as_posix()
        ref["refuri"] = url._replace(path=f"{REPO}/{kind}/osp/baoiad-1.1.0/{path}").geturl()


def setup(app):
    app.connect("doctree-resolved", resolve_links)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
