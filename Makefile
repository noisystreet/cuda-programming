SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = source
BUILDDIR      = build
PORT          ?= 8000

CLANG_FORMAT  ?= clang-format
SPHINX_LINT   ?= sphinx-lint
CODESPELL     ?= codespell
CXX_FILES     := $(wildcard examples/*.cu) $(wildcard examples/*.cuh)

# 拼写检查范围与 CI 的 pre-commit 对齐：扫全部已跟踪的文本文件，而不只是 source/
SPELL_FILES   := $(or $(shell git ls-files '*.rst' '*.md' '*.py' '*.cu' '*.cuh' '*.yml' \
                 '*.yaml' '*.txt' LICENSE Makefile 2>/dev/null), \
                 "$(SOURCEDIR)" examples README.md agents.md)

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help format format-check lint check serve examples examples-run clean Makefile

format:
	$(CLANG_FORMAT) -i $(CXX_FILES)

format-check:
	$(CLANG_FORMAT) --dry-run --Werror $(CXX_FILES)

lint:
	$(SPHINXBUILD) -b html -E -W --keep-going "$(SOURCEDIR)" "$(BUILDDIR)/html"
	$(SPHINX_LINT) "$(SOURCEDIR)"
	$(CODESPELL) --ignore-words-list=coo $(SPELL_FILES)

check: format-check lint

serve: html
	@echo "预览地址：http://localhost:$(PORT)/（Ctrl-C 结束）"
	@cd $(BUILDDIR)/html && python3 -m http.server $(PORT)

# 编译 examples/ 下的全部示例，产物在 examples/bin/（需要 nvcc）
examples:
	$(MAKE) -C examples

examples-run: examples
	$(MAKE) -C examples run

clean:
	rm -rf $(BUILDDIR) examples/bin

%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
