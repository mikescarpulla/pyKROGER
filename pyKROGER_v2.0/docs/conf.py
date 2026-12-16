"""Sphinx configuration of the pyKROGER documentation.

Build from this folder with ``sphinx-build -b html . _build/html``.  The
examples in ``gallery/`` are run during the build (sphinx-gallery), so every
plot on the site comes from the code shown beside it.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, os.path.join(HERE, 'gallery'))

project = 'pyKROGER'
author = "Mike Scarpulla's group, University of Utah"
copyright = '2026, ' + author
release = '2.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.mathjax',
    'sphinx.ext.napoleon',
    'sphinx_gallery.gen_gallery',
]

sphinx_gallery_conf = {
    'examples_dirs': ['gallery'],
    'gallery_dirs': ['examples'],
    'filename_pattern': r'/plot_',
    'ignore_pattern': r'docs_problems\.py',
    'within_subsection_order': 'FileNameSortKey',
    'download_all_examples': False,
    'remove_config_comments': True,
    'matplotlib_animations': False,
    'image_scrapers': ('matplotlib',),
}

exclude_patterns = ['_build', 'gallery/README.txt', 'MATLAB_to_Python.md', 'PORTING_STATUS.md']
html_theme = 'pydata_sphinx_theme'
html_title = 'pyKROGER'
html_static_path = ['_static']
html_theme_options = {
    'github_url': 'https://github.com/mikescarpulla/pyKROGER',
    'navigation_with_keys': False,
    'show_toc_level': 2,
}
math_number_all = False
