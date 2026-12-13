# DocuFlow AI

Document intelligence and archive management platform for Project 10, Group 08.

## Scope

Compare classical ML and deep learning on Tobacco3482, then integrate the selected model into a document reception application. The product adds batch processing, uncertainty-aware human review and explainability. Semantic search and RAG are optional.

## Repository

| Path | Purpose |
| --- | --- |
| frontend | Nuxt 4 / Vue 3 / TypeScript web application |
| backend | FastAPI API and business logic |
| ai_engine | Shared preprocessing, training and inference components |
| research | Reproducible experiments and evaluation |
| supabase | Database migrations and storage policy design |
| infra | Deployment and operational configuration |
| docs | Architecture, requirements and report |
| tests | Cross-component tests |

## Quick start (development scaffold)

Prerequisites: Python 3.11+, Node.js 22+, npm, optionally Docker.

Backend from repository root:
```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
uvicorn backend.app.main:app --reload
pytest
```

Frontend:
```sh
cd frontend
npm install
npm run dev
```

The frontend runs on port 3000 and the API on port 8000 (OpenAPI at /docs). Set NUXT_PUBLIC_API_BASE if needed. Copy .env.example to .env for Docker Compose, then run docker compose up --build.

The scaffold provides a health endpoint and landing page, not a trained classifier. No Supabase project or cloud deployment is configured yet. Generate and commit dependency lockfiles after validating the environment.

Read [architecture](docs/architecture/SAD.md), [requirements](docs/requirements.md), [research protocol](research/README.md) and [contribution guide](CONTRIBUTING.md).

Never commit datasets, real scanned documents, secrets or model weights.
