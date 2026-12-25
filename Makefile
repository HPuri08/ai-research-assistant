.PHONY: install servers api ui demo test lint docker inspector eval

install:            ## install with all extras
	pip install -e ".[rag,ui,voice,dev]"

servers:            ## run all 6 MCP servers on ports 8101-8106
	ra-servers

api:                ## FastAPI backend on :8000 (needs `make servers` running)
	ra-api

ui:                 ## Streamlit frontend on :8501
	streamlit run frontend/app.py

demo:               ## quickest start: one command, MCP servers run in-process
	ra-research "How do parameter-efficient fine-tuning methods for large language models compare?" --in-process --approve

test:
	pytest -q

lint:
	ruff check src tests

eval:               ## benchmark retrieval + citation quality (makes real API calls)
	python evals/run_evals.py --in-process

docker:
	docker compose up --build

inspector:          ## debug a single server with the official MCP Inspector
	npx @modelcontextprotocol/inspector python -m research_assistant.mcp_servers.paper_search
