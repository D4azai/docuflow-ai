# DocuFlow AI frontend — initial workspace

Nuxt 4 and Vue 3 development workspace. Uses the existing Nuxt UI/Tailwind scaffold, with custom responsive styles. No additional npm dependencies.

From the repository root, after the backend is configured:
```bash
set -a
source .env
set +a
export NUXT_PUBLIC_SUPABASE_URL="$SUPABASE_URL"
export NUXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY="$SUPABASE_PUBLISHABLE_KEY"
cd frontend
npm install --no-audit --no-fund
npm run dev
```

For stricter secret isolation, launch the frontend with only the three public environment values in a separate terminal (do not source the backend .env):
```bash
cd frontend
export NUXT_PUBLIC_API_BASE=http://localhost:8000/api/v1
export NUXT_PUBLIC_SUPABASE_URL=https://xhcbpludgdrsobrxrmco.supabase.co
export NUXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY=sb_publishable_REPLACE_LOCALLY
npm run dev
```
Never set a NUXT_PUBLIC secret/service-role key. Open http://localhost:3000 (not 127.0.0.1, unless backend CORS is configured accordingly). Create and confirm a dedicated test user in Supabase Authentication > Users; do not use your database password. Start the configured FastAPI API and worker in separate terminals.

Sign in, upload a non-sensitive JPEG/PNG/single-page TIFF <=20 MiB, inspect the queue, run the worker, refresh the list and inspect category scores. Archive navigation lists existing human-verified records. Statistics are page counts, not global totals. This slice does not implement review submission, original image preview, self-service registration, token refresh or automatic polling. Access token is kept only in component memory; refresh or expiry requires re-login. Sign-out requests local session revocation and clears UI immediately. Backend Auth and RLS remain the authorization boundaries. Do not deploy publicly yet.

Validation: npm run typecheck and npm run build. Actual browser/hosted end-to-end verification must be performed locally with real test credentials. No user or secret values committed.
