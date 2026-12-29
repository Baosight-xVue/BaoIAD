"""Resolve checkout-relative Markdown links in the standalone Sphinx site."""

from pathlib import Path
from urllib.parse import unquote, urlsplit

from docutils import nodes
from sphinx.util import logging

logger = logging.getLogger(__name__)


def resolve_links(app, doctree, docname):
    if app.builder.format != 'html':
        return
    source = Path(app.srcdir).resolve()
    repo = source.parent.parent
    for node in doctree.findall(nodes.reference):
        url = urlsplit(node.get('refuri', ''))
        if url.scheme or url.netloc or not url.path or node.get('internal'):
            continue
        target = (source / Path(docname).parent / unquote(url.path)).resolve()
        if not target.is_relative_to(repo) or not target.exists():
            logger.warning('Missing repository link: %s', url.path, location=node)
            continue
        if target.is_relative_to(source) and target.suffix in ('.rst', '.md'):
            dest = target.relative_to(source).with_suffix('').as_posix()
            if dest in app.env.found_docs:
                path = app.builder.get_relative_uri(docname, dest)
                node['refuri'] = url._replace(path=path).geturl()
                node['internal'] = True
                continue
        kind = 'tree' if target.is_dir() else 'blob'
        root = f'https://github.com/Baosight-xVue/BaoIAD/{kind}/v{app.config.release}/'
        node['refuri'] = root + url._replace(path=target.relative_to(repo).as_posix()).geturl()


def setup(app):
    app.connect('doctree-resolved', resolve_links)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
