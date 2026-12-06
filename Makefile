PYTHON ?= python

.PHONY: test run bench docker

test:
	$(PYTHON) -m unittest discover -s tests -v

run:
	$(PYTHON) -m src.main

bench:
	$(PYTHON) -m src.main --n-instruments 10000

docker:
	docker build -t yubi-illiquid-valuation .
	docker run --rm yubi-illiquid-valuation
