.PHONY: setup data pipeline test all
setup:     ; pip install -r requirements.txt
data:      ; python scripts/prepare_data.py --download-bus
pipeline:  ; python run_pipeline.py
test:      ; python -m pytest -q tests
all: data pipeline test
