# Linux 实用手册 - Sphinx Configuration

project = 'CUDA 编程实战'
author = '快乐的Shepherd'
copyright = '2023-2026, 快乐的Shepherd'

version = '0.1'
release = '0.1'

language = 'zh_CN'
extensions = []
templates_path = ['_templates']
exclude_patterns = ['_build']

html_theme = 'sphinx_rtd_theme'
html_theme_options = {
    'collapse_navigation': False,
    'navigation_depth': 3,
}
html_static_path = ['_static']
html_css_files = ['css/custom.css']

source_suffix = {'.rst': 'restructuredtext'}
