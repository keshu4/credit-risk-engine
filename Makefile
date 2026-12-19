SHELL := /bin/bash
RUN   := uv run
PY    := $(RUN) python -m credit_risk_engine
IMAGE ?= credit-risk-engine
PORT  ?= 7860
URL   ?=
SPACE ?=

.PHONY: setup test lint smoke data features split tune train evaluate profit explain bundle \
        pipeline xgb submit requirements serve docker-build docker-run latency latency-live \
        report hf-space

setup:
	uv sync

test:
	$(RUN) pytest -q

lint:
	$(RUN) ruff check . && $(RUN) ruff format --check .

smoke:
	$(RUN) python tests/smoke.py

data:
	$(PY).data.download
	$(PY).data.convert

features:
	$(PY).features.build

split:
	$(PY).modeling.split

tune:
	$(PY).modeling.tune --trials 25

train:
	$(PY).modeling.train --model lgbm

evaluate:
	$(PY).modeling.evaluate --model lgbm

profit:
	$(PY).modeling.profit --model lgbm

explain:
	$(PY).modeling.explain

bundle:
	$(PY).serving.export

pipeline: features split train evaluate profit explain bundle requirements report

xgb:
	$(PY).modeling.train --model xgb
	$(PY).modeling.evaluate --model xgb

submit:
	$(PY).modeling.submit --model lgbm --submit
	$(PY).serving.export
	$(PY).report

requirements:
	uv export --no-default-groups --no-hashes --no-emit-project --format requirements-txt \
		-o deploy/requirements-serve.txt

serve:
	$(RUN) uvicorn credit_risk_engine.serving.app:app --port $(PORT)

docker-build: requirements
	docker build -f deploy/Dockerfile -t $(IMAGE) .

docker-run:
	docker run --rm -p $(PORT):7860 --name $(IMAGE) $(IMAGE)

latency:
	$(PY).serving.loadtest --url http://localhost:$(PORT) --label local

latency-live:
	@test -n "$(URL)" || (echo "usage: make latency-live URL=https://your-app" && exit 1)
	$(PY).serving.loadtest --url $(URL) --label live

report:
	$(PY).report $(if $(URL),--url $(URL),)

hf-space:
	@test -n "$(SPACE)" || (echo "usage: make hf-space SPACE=<hf-user>/<name>" && exit 1)
	$(RUN) python deploy/hf_space.py --space $(SPACE) --wait
