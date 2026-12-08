PY ?= python

.PHONY: all data figures test

all: data figures

data:
	$(PY) scripts/reproduce.py

figures:
	$(PY) scripts/figures.py

test:
	$(PY) -m pytest -q
