# Contribution guide

- main: reviewed, stable snapshots; develop: integration branch.
- Create feature/*, fix/*, or research/* from develop. Open a PR to develop; release via develop to main.
- Prefer conventional commit prefixes: feat, fix, docs, test, refactor, chore.
- Include tests and documentation with each change. Never report invented metrics.
- One teammate should review changes before merging; branch protection is not yet configured.
- Keep shared interfaces stable; discuss contract changes in PRs.
- Python: Ruff and pytest. TypeScript: Nuxt typecheck. Generate lockfiles before deployment.
