PY ?= python
export PYTHONPATH := src

.PHONY: install data benchmark report app test lint smoke clean

install:
	$(PY) -m pip install -e ".[neural,app,dev]"

data:  ## download NFCorpus (2.4 MB, checksum-verified)
	$(PY) -c "from clinical_rag.data import download_nfcorpus; download_nfcorpus('data/raw')"

benchmark:  ## embeds the corpus with two models and reranks; resumable, about 40 minutes on a laptop CPU
	$(PY) scripts/run_benchmark.py

report:  ## tables, figures and the README results block
	$(PY) scripts/make_report.py

app:
	$(PY) -m clinical_rag.app

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

smoke:  ## whole pipeline on a toy corpus with stand-in models: no downloads, no PyTorch
	$(PY) scripts/smoke.py

clean:
	rm -rf results/smoke .pytest_cache .ruff_cache
