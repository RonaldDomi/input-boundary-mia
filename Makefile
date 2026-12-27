.PHONY: test compile stats figures repo-visuals verify anon-bundle clean-cache

test:
	uv run python tests/test_sanity.py

compile:
	uv run python -m py_compile src/*.py
	bash -n jobs/*.sh scripts/*.sh

stats:
	uv run python src/stats_repair.py

figures:
	uv run python src/make_figures.py

repo-visuals:
	uv run python src/make_repo_visuals.py

verify: compile test stats

anon-bundle:
	bash scripts/make_anonymous_bundle.sh

clean-cache:
	rm -rf src/__pycache__ tests/__pycache__
