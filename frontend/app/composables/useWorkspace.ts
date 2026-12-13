import type { DocumentDetail, DocumentRow, UploadReceipt } from '~/types/documents'

class RequestError extends Error {
  constructor(public readonly status: number, message: string) {
    super(message)
  }
}

// No browser persistence or SSR serialization of access/refresh tokens.
// Local development session: users sign in again after expiry or reload.
export function useWorkspace() {
  const config = useRuntimeConfig()
  const token = shallowRef('')
  const email = ref('')
  const documents = ref<DocumentRow[]>([])
  const detail = ref<DocumentDetail | null>(null)
  const error = ref('')
  const notice = ref('')
  const busy = ref(false)
  const loading = ref(false)
  const loadingDetail = ref(false)
  const offset = ref(0)
  const pageSize = 20
  const view = ref<'documents' | 'archive'>('documents')
  const selectedCategory = ref('')
  let generation = 0
  let listVersion = 0
  let detailVersion = 0
  let expiry: ReturnType<typeof setTimeout> | undefined

  function safeConfig() {
    const supabase = new URL(config.public.supabaseUrl)
    const api = new URL(config.public.apiBase)
    if (supabase.protocol !== 'https:' || !supabase.hostname.endsWith('.supabase.co')
      || supabase.username || supabase.password || supabase.search || supabase.hash
      || (supabase.pathname !== '/' && supabase.pathname !== '')) throw new Error('Invalid project configuration')
    if ((api.protocol !== 'https:' && !(api.protocol === 'http:' && ['localhost', '127.0.0.1'].includes(api.hostname)))
      || api.username || api.password || api.search || api.hash) throw new Error('Invalid API configuration')
    if (!config.public.supabasePublishableKey.startsWith('sb_publishable_')) throw new Error('Invalid publishable key')
    return { supabase: supabase.origin, api: api.href.replace(/\/$/, '') }
  }

  function clearSession() {
    generation++
    listVersion++
    detailVersion++
    if (expiry) clearTimeout(expiry)
    token.value = ''
    email.value = ''
    documents.value = []
    detail.value = null
    offset.value = 0
    view.value = 'documents'
    selectedCategory.value = ''
    notice.value = ''
    busy.value = false
    loading.value = false
    loadingDetail.value = false
  }

  async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const current = token.value
    const stamp = generation
    if (!current) throw new RequestError(401, 'Sign in to continue.')
    const response = await fetch(safeConfig().api + path, {
      ...init,
      headers: { ...init.headers, Authorization: 'Bearer ' + current },
      cache: 'no-store', redirect: 'error', signal: AbortSignal.timeout(90000)
    })
    if (stamp !== generation) throw new Error('Session changed')
    if (response.status === 401) {
      clearSession()
      error.value = 'Your session expired. Please sign in again.'
      throw new RequestError(401, error.value)
    }
    if (!response.ok) throw new RequestError(response.status,
      response.status === 503 ? 'Service unavailable or outcome uncertain. Refresh before retrying.'
      : response.status === 429 ? 'The upload service is busy. Try again shortly.'
      : response.status === 404 ? 'Document not found.'
      : response.status === 400 || response.status === 415 ? 'The selected document is invalid or unsupported.'
      : 'The request could not be completed.')
    return await response.json() as T
  }

  function message(err: unknown, fallback: string) {
    return err instanceof RequestError ? err.message : fallback
  }

  async function signIn(address: string, password: string) {
    if (busy.value) return
    const stamp = ++generation
    busy.value = true
    error.value = ''
    try {
      const { supabase } = safeConfig()
      const response = await fetch(supabase + '/auth/v1/token?grant_type=password', {
        method: 'POST',
        headers: { apikey: config.public.supabasePublishableKey, 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: address, password }),
        cache: 'no-store', redirect: 'error', signal: AbortSignal.timeout(30000)
      })
      if (!response.ok) throw new RequestError(response.status, 'Sign-in failed. Check your credentials and account confirmation.')
      const session = await response.json() as { access_token?: string; expires_in?: number; user?: { email?: string } }
      if (stamp !== generation) return
      if (!session.access_token || !session.expires_in || session.expires_in <= 0) throw new Error('Invalid session')
      token.value = session.access_token
      email.value = session.user?.email || address
      expiry = setTimeout(() => {
        clearSession()
        error.value = 'Your session expired. Please sign in again.'
      }, Math.min(session.expires_in * 1000, 2147483647))
      await refresh()
    } catch (err) {
      if (stamp === generation) error.value = message(err, 'Unable to sign in. Check the frontend configuration and network.')
    } finally {
      if (stamp === generation) busy.value = false
    }
  }

  async function signOut() {
    const current = token.value
    clearSession()
    error.value = ''
    if (!current) return
    const stamp = generation
    try {
      const response = await fetch(safeConfig().supabase + '/auth/v1/logout?scope=local', {
        method: 'POST',
        headers: { apikey: config.public.supabasePublishableKey, Authorization: 'Bearer ' + current },
        redirect: 'error', signal: AbortSignal.timeout(10000)
      })
      if (!response.ok) throw new Error('Logout failed')
    } catch {
      if (stamp === generation) error.value = 'Signed out locally. Server session revocation could not be confirmed.'
    }
  }

  async function refresh() {
    if (!token.value) return
    const stamp = generation
    const version = ++listVersion
    loading.value = true
    error.value = ''
    const query = new URLSearchParams({ limit: String(pageSize), offset: String(offset.value) })
    if (view.value === 'archive' && selectedCategory.value) query.set('category', selectedCategory.value)
    try {
      const rows = await request<DocumentRow[]>('/' + view.value + '?' + query.toString())
      if (stamp === generation && version === listVersion) documents.value = rows
    } catch (err) {
      if (stamp === generation && version === listVersion) error.value = message(err, 'Unable to load documents.')
    } finally {
      if (stamp === generation && version === listVersion) loading.value = false
    }
  }

  function changeView(next: 'documents' | 'archive') {
    view.value = next
    offset.value = 0
    selectedCategory.value = ''
    documents.value = []
    closeDetail()
    void refresh()
  }

  function changePage(delta: number) {
    offset.value = Math.max(0, Math.min(10000, offset.value + delta * pageSize))
    closeDetail()
    void refresh()
  }

  function closeDetail() {
    detailVersion++
    detail.value = null
    loadingDetail.value = false
  }

  async function openDetail(id: string) {
    const stamp = generation
    const version = ++detailVersion
    detail.value = null
    loadingDetail.value = true
    error.value = ''
    try {
      const row = await request<DocumentDetail>('/documents/' + encodeURIComponent(id))
      if (stamp === generation && version === detailVersion) detail.value = row
    } catch (err) {
      if (stamp === generation && version === detailVersion) error.value = message(err, 'Unable to load prediction.')
    } finally {
      if (stamp === generation && version === detailVersion) loadingDetail.value = false
    }
  }

  async function upload(file: File) {
    if (busy.value || !token.value) return
    if (!['image/png', 'image/jpeg', 'image/tiff'].includes(file.type)
      || file.size < 1 || file.size > 20 * 1024 * 1024) {
      error.value = 'Choose a JPEG, PNG or single-page TIFF of at most 20 MiB.'
      return
    }
    const stamp = generation
    busy.value = true
    error.value = ''
    notice.value = ''
    try {
      const receipt = await request<UploadReceipt>('/documents?' + new URLSearchParams({ filename: file.name }), {
        method: 'POST', headers: { 'Content-Type': file.type }, body: file
      })
      if (stamp !== generation) return
      notice.value = 'Document queued. Start the worker to process it.'
      view.value = 'documents'
      offset.value = 0
      selectedCategory.value = ''
      await refresh()
      if (stamp === generation) await openDetail(receipt.document_id)
    } catch (err) {
      if (stamp === generation) error.value = message(err, 'Upload outcome uncertain. Refresh before retrying.')
    } finally {
      if (stamp === generation) busy.value = false
    }
  }

  onScopeDispose(clearSession)
  return { signedIn: computed(() => Boolean(token.value)), email, documents, detail, error, notice,
    busy, loading, loadingDetail, offset, pageSize, view, selectedCategory, signIn, signOut,
    refresh, changeView, changePage, openDetail, closeDetail, upload }
}
