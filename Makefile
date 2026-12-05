.PHONY: run test eval dashboard docker-build docker-run

PYTHON ?= python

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
