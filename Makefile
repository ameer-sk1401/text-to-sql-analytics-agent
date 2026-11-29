.PHONY: install seed run test eval optimize sft docker-up docker-down

install:
	python3 -m venv .venv
	. .venv/bin/activate && pip install -r requirements-dev.txt

seed:
	python3 scripts/seed_demo.py --overwrite

run:
	python3 scripts/seed_demo.py
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

test:
	python3 -m unittest discover -s tests -v

eval:
	python3 scripts/run_evals.py --dataset data/evals/domain_questions.jsonl --limit 30

optimize:
	python3 scripts/optimize_dspy.py --dataset data/evals/domain_questions.jsonl --limit 30

sft:
	python3 scripts/prepare_sft_data.py --count 8000 --output data/sft/train.jsonl

docker-up:
	docker compose up --build

docker-down:
	docker compose down
