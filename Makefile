.PHONY: run test eval dashboard docker-build docker-run

ifeq ($(OS),Windows_NT)
    ifneq ("$(wildcard .venv/Scripts/python.exe)","")
        PYTHON ?= .venv\Scripts\python.exe
    else
        PYTHON ?= python
    endif
else
    ifneq ("$(wildcard .venv/bin/python)","")
        PYTHON ?= .venv/bin/python
    else
        PYTHON ?= python
    endif
endif

test:
	$(PYTHON) -m pytest -v

run:
	$(PYTHON) -m pytest -q
	$(PYTHON) -m src.cli

eval:
	$(PYTHON) -m src.eval

dashboard:
	$(PYTHON) -m src.dashboard.server

docker-build:
	docker build -t glassbox-mm .

docker-run: docker-build
	docker run --rm glassbox-mm
