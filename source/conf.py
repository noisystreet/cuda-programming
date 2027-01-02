# CUDA 编程实战 - Sphinx Configuration

project = 'CUDA 编程实战'
author = '快乐的Shepherd'
copyright = '2023-2026, 快乐的Shepherd'

version = '0.1'
release = '0.1'

language = 'zh_CN'
extensions = [
    'sphinxcontrib.mermaid',
]
templates_path = ['_templates']
exclude_patterns = ['_build']

html_theme = 'sphinx_rtd_theme'
html_theme_options = {
    'collapse_navigation': False,
    'navigation_depth': 3,
}
html_static_path = ['_static']
html_css_files = ['css/custom.css', 'css/mermaid.css']
html_baseurl = 'https://noisystreet.github.io/cuda-programming/'

# Mermaid 图统一使用 neutral 浅色主题：sphinxcontrib-mermaid 会按浏览器深色偏好
# 在 dark_theme / light_theme 之间切换，两者都固定成 neutral，避免出现黑底黑字。
mermaid_output_format = 'raw'
mermaid_dark_theme = 'neutral'
mermaid_light_theme = 'neutral'
mermaid_width = '100%'
mermaid_height = 'auto'
mermaid_init_config = {
    'startOnLoad': False,
    'theme': 'neutral',
    'themeVariables': {
        'darkMode': False,
        'primaryColor': '#ffffff',
        'secondaryColor': '#ffffff',
        'tertiaryColor': '#ffffff',
        'primaryTextColor': '#1a1a1a',
        'textColor': '#1a1a1a',
        'primaryBorderColor': '#9aa0a6',
        'lineColor': '#555',
    },
    'flowchart': {
        'useMaxWidth': True,
        'htmlLabels': True,
        'nodeSpacing': 30,
        'rankSpacing': 35,
    },
}

source_suffix = {'.rst': 'restructuredtext'}
