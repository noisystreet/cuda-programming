SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = source
BUILDDIR      = build

CLANG_FORMAT  ?= clang-format
SPHINX_LINT   ?= sphinx-lint
CODESPELL     ?= codespell
CXX_FILES     := $(wildcard examples/*.cu) $(wildcard examples/*.cuh)

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help format format-check lint check Makefile

format:
	$(CLANG_FORMAT) -i $(CXX_FILES)

format-check:
	$(CLANG_FORMAT) --dry-run --Werror $(CXX_FILES)

lint:
	$(SPHINXBUILD) -b html -E -W --keep-going "$(SOURCEDIR)" "$(BUILDDIR)/html"
	$(SPHINX_LINT) "$(SOURCEDIR)"
	$(CODESPELL) --ignore-words-list=coo "$(SOURCEDIR)" examples README.md

check: format-check lint

%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
