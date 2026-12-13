# Supabase

Planned: Auth, PostgreSQL, private Storage and durable processing queue; optional pgvector. No cloud project is connected or modified by this scaffold.

Before applying migrations, design workspace membership, roles, document ownership, prediction history, review audit, and job idempotency. Verify access with separate users. Enable RLS on exposed tables and enforce ownership; keep server secret keys out of browser builds. Use private storage and authorized short-lived URLs. Worker privileges require explicit authorization boundaries.

Migrations will be reviewed and committed after the schema is agreed.
