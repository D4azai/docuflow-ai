<script setup lang="ts">
import type { DocumentStatus } from '~/types/documents'

const {
  signedIn, email, documents, detail, error, notice, busy, loading, loadingDetail,
  offset, pageSize, view, selectedCategory, signIn, signOut, refresh, changeView,
  changePage, openDetail, closeDetail, upload
} = useWorkspace()
const address = ref('')
const password = ref('')
const file = shallowRef<File | null>(null)
const fileInput = ref<HTMLInputElement | null>(null)
const categories = ['ADVE','Email','Form','Letter','Memo','News','Note','Report','Resume','Scientific']
const statusNames: Record<DocumentStatus, string> = {
  uploading: 'Uploading', queued: 'Queued', processing: 'Processing',
  review_required: 'Review required', archive_candidate: 'Archive candidate',
  archived: 'Archived', rejected: 'Rejected', failed: 'Failed'
}
const pending = computed(() => documents.value.filter(d => ['uploading','queued','processing'].includes(d.status)).length)
const awaiting = computed(() => documents.value.filter(d => ['review_required','archive_candidate'].includes(d.status)).length)
const archived = computed(() => documents.value.filter(d => d.status === 'archived').length)
const prediction = computed(() => detail.value?.results[0])
const sortedScores = computed(() => [...(prediction.value?.scores ?? [])].sort((a,b) => b.confidence-a.confidence))
function percent(n: number) { return (n*100).toFixed(1) + '%' }
function size(n: number) { return n >= 1024*1024 ? (n/1024/1024).toFixed(1)+' MiB' : Math.max(1,Math.round(n/1024))+' KiB' }
function date(value: string) { return new Date(value).toLocaleDateString() }
async function login() {
  const entered = password.value
  password.value = ''
  await signIn(address.value, entered)
}
function choose(event: Event) {
  const input = event.target as HTMLInputElement
  file.value = input.files?.[0] ?? null
}
async function submitUpload() {
  if (!file.value) return
  const selected = file.value
  file.value = null
  if (fileInput.value) fileInput.value.value = ''
  await upload(selected)
}
function filterArchive() {
  offset.value = 0
  closeDetail()
  void refresh()
}
watch(signedIn, (value) => {
  if (!value) {
    file.value = null
    password.value = ''
  }
})
useHead({ title: 'DocuFlow AI — Document intelligence' })
</script>

<template>
  <div class="df-shell">
    <header class="df-header">
      <div class="df-brand"><span class="df-mark" aria-hidden="true"><svg viewBox="0 0 32 32" fill="none"><path d="M8 5h10l6 6v16H8z" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><path d="M18 5v7h6M12 17h8M12 21h5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg></span><div>DocuFlow <span>AI</span><small>DOCUMENT INTELLIGENCE</small></div></div>
      <div v-if="signedIn" class="df-user"><span>{{ email }}</span><button class="df-button secondary" @click="signOut">Sign out</button></div>
      <span v-else class="df-env">Development workspace</span>
    </header>

    <main v-if="!signedIn" class="df-login">
      <section class="df-intro">
        <p class="df-eyebrow">AI-POWERED DOCUMENT MANAGEMENT</p>
        <h1>Turn scanned files into<br><span>organized knowledge.</span></h1>
        <p>Multimodal classification, confidence-aware decisions and a private digital archive.</p>
        <div class="df-feature"><span>01</span> Upload securely</div>
        <div class="df-feature"><span>02</span> Classify with visual and textual intelligence</div>
        <div class="df-feature"><span>03</span> Verify before archiving</div>
      </section>
      <form class="df-panel df-signin" @submit.prevent="login">
        <p class="df-eyebrow">PRIVATE WORKSPACE</p>
        <h2>Welcome back</h2>
        <p>Sign in with your registered Supabase account.</p>
        <label for="email">Email address</label>
        <input id="email" v-model="address" type="email" autocomplete="username" required maxlength="254" placeholder="you@example.com">
        <label for="password">Password</label>
        <input id="password" v-model="password" type="password" autocomplete="current-password" required>
        <p v-if="error" class="df-error" role="alert">{{ error }}</p>
        <button class="df-button primary" :disabled="busy" type="submit">{{ busy ? 'Signing in…' : 'Sign in' }}</button>
        <small>Development session stays in memory. Reloading requires a new sign-in.</small>
      </form>
    </main>

    <div v-else class="df-workspace">
      <aside class="df-sidebar">
        <p class="df-eyebrow">WORKSPACE</p>
        <button :class="['df-nav', { active: view === 'documents' }]" @click="changeView('documents')"><span>▤</span> Documents</button>
        <button :class="['df-nav', { active: view === 'archive' }]" @click="changeView('archive')"><span>▣</span> Verified archive</button>
        <div class="df-sidebar-note"><strong>Human-in-the-loop</strong><p>AI predictions remain suggestions until reviewed.</p></div>
      </aside>
      <main class="df-content">
        <div class="df-pagehead">
          <div><p class="df-eyebrow">DOCUMENT OPERATIONS</p><h1>{{ view === 'documents' ? 'Your documents' : 'Verified archive' }}</h1><p>{{ view === 'documents' ? 'Upload, monitor and inspect AI classifications.' : 'Browse documents with verified final categories.' }}</p></div>
          <button class="df-button secondary" :disabled="loading" @click="refresh">{{ loading ? 'Refreshing…' : 'Refresh' }}</button>
        </div>
        <div v-if="error" class="df-error" role="alert">{{ error }}</div>
        <div v-if="notice" class="df-notice" role="status">{{ notice }}</div>

        <template v-if="view === 'documents'">
          <div class="df-stats">
            <div class="df-panel"><small>ON THIS PAGE</small><strong>{{ documents.length }}</strong><span>Documents</span></div>
            <div class="df-panel"><small>PROCESSING</small><strong>{{ pending }}</strong><span>Pending or active</span></div>
            <div class="df-panel"><small>VERIFICATION</small><strong>{{ awaiting }}</strong><span>Awaiting review</span></div>
            <div class="df-panel"><small>ARCHIVED</small><strong>{{ archived }}</strong><span>Verified documents</span></div>
          </div>
          <form class="df-panel df-upload" @submit.prevent="submitUpload">
            <div><h2>Upload a scanned document</h2><p>JPEG, PNG or single-page TIFF · 20 MiB maximum</p></div>
            <input ref="fileInput" aria-label="Choose document" type="file" accept="image/jpeg,image/png,image/tiff,.tif,.tiff" :disabled="busy" @change="choose">
            <button class="df-button primary" type="submit" :disabled="!file || busy">{{ busy ? 'Uploading…' : 'Upload and classify' }}</button>
          </form>
        </template>
        <div v-else class="df-filter"><label for="category">Final category</label><select id="category" v-model="selectedCategory" @change="filterArchive"><option value="">All categories</option><option v-for="c in categories" :key="c" :value="c">{{ c }}</option></select></div>

        <section class="df-panel df-list" aria-label="Document list">
          <div class="df-list-head"><h2>{{ view === 'documents' ? 'Recent documents' : 'Archived documents' }}</h2><small>Page {{ Math.floor(offset/pageSize)+1 }}</small></div>
          <p v-if="loading" class="df-empty" role="status">Loading documents…</p>
          <p v-else-if="!documents.length" class="df-empty">{{ view === 'documents' ? 'No documents yet. Upload your first scan.' : 'No archived documents in this view.' }}</p>
          <div v-else class="df-table-wrap"><table><thead><tr><th>File name</th><th>Status</th><th>Final category</th><th>Uploaded</th><th>Size</th><th><span class="sr-only">Details</span></th></tr></thead>
            <tbody><tr v-for="row in documents" :key="row.id">
              <td class="df-filename">{{ row.original_name }}</td><td><span :class="['df-status',row.status]">{{ statusNames[row.status] }}</span></td><td>{{ row.final_category || '—' }}</td><td>{{ date(row.created_at) }}</td><td>{{ size(row.size_bytes) }}</td>
              <td><button class="df-link" @click="openDetail(row.id)">Inspect</button></td>
            </tr></tbody>
          </table></div>
          <div class="df-pagination"><button class="df-button secondary" :disabled="offset===0 || loading" @click="changePage(-1)">Previous</button><button class="df-button secondary" :disabled="documents.length < pageSize || loading || offset >= 10000" @click="changePage(1)">Next</button></div>
        </section>

        <section v-if="loadingDetail || detail" class="df-panel df-detail" aria-label="Document details">
          <div class="df-list-head"><h2>Classification details</h2><button class="df-link" @click="closeDetail">Close</button></div>
          <p v-if="loadingDetail" role="status">Loading prediction…</p>
          <template v-else-if="detail">
            <h3 class="df-filename">{{ detail.original_name }}</h3>
            <span :class="['df-status',detail.status]">{{ statusNames[detail.status] }}</span>
            <div v-if="prediction" class="df-result">
              <div class="df-prediction"><small>AI PREDICTED CATEGORY</small><strong>{{ prediction.predicted_category }}</strong><p>{{ percent(prediction.confidence) }} calibrated confidence</p><small>{{ prediction.model_version }}</small><p>Visual: {{ prediction.visual_category }} · Text: {{ prediction.text_category || 'Unavailable' }}</p><p>OCR: {{ prediction.ocr_status }}</p><p v-if="prediction.review_reasons.length">Review reasons: {{ prediction.review_reasons.join(', ') }}</p></div>
              <div class="df-scores"><h3>Category scores</h3><div v-for="score in sortedScores" :key="score.label" class="df-score"><span>{{ score.label }}</span><div class="df-track"><div :style="{width: percent(score.confidence)}"></div></div><span>{{ percent(score.confidence) }}</span></div></div>
              <p class="df-footnote">Review decisions and original-image preview will be added in the next UI phase. A prediction alone does not archive a document.</p>
            </div>
            <p v-else>No prediction yet. Start the worker and refresh this document.</p>
            <button class="df-button secondary" @click="openDetail(detail.id)">Refresh details</button>
          </template>
        </section>
      </main>
    </div>
  </div>
</template>
