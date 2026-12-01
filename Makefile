.PHONY: test check demo

test:
	python -m unittest discover -s tests -v

check:
	python scripts/check_release.py

demo:
	python examples/minimal_demo.py
