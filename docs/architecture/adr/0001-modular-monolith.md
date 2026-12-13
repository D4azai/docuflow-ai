# ADR 0001 — Modular monolith and monorepo

Status: proposed architecture v1.0

Use Nuxt and FastAPI with a shared Python AI engine and independently runnable worker. Maintain frontend, backend, research and infra in one repository. Avoid microservices, Kubernetes and a separate message broker until requirements justify them. Benefits: simpler integration and fewer operational dependencies. Trade-off: shared releases and explicit module boundaries.
