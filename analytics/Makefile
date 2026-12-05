.PHONY: target-lab list-runs

target-lab:
	@if [ -z "$(NAME)" ]; then echo "Usage: make target-lab NAME=<config>"; exit 1; fi
	python3 -m target_lab.cli run --config target_lab/configs/$(NAME).yaml

list-runs:
	@ls -1t runs/target_lab/ 2>/dev/null | head -20