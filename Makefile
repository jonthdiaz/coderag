.PHONY: install lint format test eval clean

install:
	uv sync --all-extras

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest -q

# Index this repository and score it against the golden queries.
eval:
	uv run coderag index .
	mkdir -p eval-results
	uv run coderag eval examples/golden/self.yaml \
		--json eval-results/self.json \
		--markdown eval-results/self.md

clean:
	rm -rf .coderag eval-results .pytest_cache .ruff_cache
