.PHONY: run test eval setup dashboard docker-build docker-run

ifeq ($(OS),Windows_NT)
    VENV_DIR := .venv
    VENV_PY := .venv\Scripts\python.exe
    HAS_VENV := $(wildcard .venv/Scripts/python.exe)
    NULL_DEV := NUL
else
    VENV_DIR := .venv
    VENV_PY := .venv/bin/python
    HAS_VENV := $(wildcard .venv/bin/python)
    NULL_DEV := /dev/null
endif

ifneq ("$(HAS_VENV)","")
    PYTHON ?= $(VENV_PY)
    NEED_SETUP :=
else
    PYTHON ?= python
    HAS_PYTEST := $(shell $(PYTHON) -c "import pytest" 2>$(NULL_DEV) && echo ok)
    ifeq ("$(HAS_PYTEST)","ok")
        NEED_SETUP :=
    else
        NEED_SETUP := setup
        PYTHON := $(VENV_PY)
    endif
endif

setup:
	python -m venv $(VENV_DIR)
	$(VENV_PY) -m pip install --quiet -r requirements.txt

test: $(NEED_SETUP)
	$(PYTHON) -m pytest -v

run: $(NEED_SETUP)
	$(PYTHON) -m pytest -q
	$(PYTHON) -m src.cli

eval: $(NEED_SETUP)
	$(PYTHON) -m src.eval

dashboard: $(NEED_SETUP)
	$(PYTHON) -m src.dashboard.server

docker-build:
	docker build -t glassbox-mm .

docker-run: docker-build
	docker run --rm glassbox-mm
