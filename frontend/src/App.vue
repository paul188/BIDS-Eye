<script setup lang="ts">
import { ref, computed, watch, nextTick, onMounted } from 'vue'
import { useChatStore } from './stores/chat'
import { api, RateLimitError } from './api'
import MessageBubble from './components/MessageBubble.vue'
import LoginView from './components/LoginView.vue'
import LogoMark from './components/LogoMark.vue'
import InputBar from './components/InputBar.vue'
import CatalogueNote from './components/CatalogueNote.vue'
import CookieBanner from './components/CookieBanner.vue'
import { useRateLimit } from './composables/useRateLimit'

// null until /api/auth/me answers: the session cookie is HttpOnly, so the page
// can only learn whether it is signed in by asking the backend.
const isLoggedIn = ref<boolean | null>(null)

// Everyone starts as a guest on the search page (backend GUEST_SEARCH). The
// sign-in page comes up only when signing in is needed, with this reason;
// null: not shown. It also comes up after a sign-in that ended at GitHub
// without one (LoginView shows that notice).
const SIGN_IN_FOR = {
  dailyLimit: 'Sign in to keep searching today.',
  guestCap: 'Guest searches are used up for today. Sign in to keep searching.',
  remember: 'Sign in to keep your searches and results across browsers.',
  search: 'Sign in to search.',
  expired: 'Your sign-in has expired. Sign in again to use your saved searches.',
}
const signInReason = ref<string | null>(new URLSearchParams(window.location.search).has('login') ? '' : null)

async function logout() {
  try {
    await api.logout()
  } catch {
    // Signed out locally either way; the cookie expires on its own.
  }
  store.forgetServerHistory()
  isLoggedIn.value = false
}

// ── Rate limiting ──────────────────────────────────────────────────────────────
const {
  rateLimitedUntil,
  rateLimitWindow,
  rateLimitCount,
  rateLimitGuest,
  rateLimitShared,
  countdownDisplay,
  startRateLimit,
} = useRateLimit()

const store = useChatStore()
const input = ref('')
const messagesContainer = ref<HTMLElement | null>(null)
const inputBar = ref<InstanceType<typeof InputBar> | null>(null)
const drawerOpen = ref(false)

// "Remember my searches and search results": the user's consent to keeping
// their searches on the server (backend/services/stores/search_history.py).
// Turning it off deletes them there, so it asks first.
const rememberBusy = ref(false)
async function toggleRemember() {
  if (rememberBusy.value) return
  if (!isLoggedIn.value) {
    signInReason.value = SIGN_IN_FOR.remember
    return
  }
  const turnOn = !store.rememberOnServer
  if (
    !turnOn &&
    !window.confirm('Delete your saved searches from the server? Searches made in this browser stay in its history.')
  )
    return
  rememberBusy.value = true
  try {
    await store.setRememberOnServer(turnOn)
  } finally {
    rememberBusy.value = false
  }
}
const retentionText = computed(() => {
  const months = Math.round(store.retentionDays / 30.4)
  return months >= 2 ? `${months} months` : `${store.retentionDays} days`
})

// History: one entry per search page, newest first; the empty start page is not listed.
const historyEntries = computed(() => [...store.conversations].reverse().filter(c => c.messages.length))

// The latest question's box above its results is the search field, unless an
// earlier question was clicked: then that box becomes the field, in place.
const lastUserId = computed(() => {
  const users = store.currentMessages.filter(m => m.role === 'user')
  return users.length ? users[users.length - 1].id : null
})
const editingId = ref<number | null>(null)
const queryBarId = computed(() => editingId.value ?? lastUserId.value)
function setQueryBar(el: unknown) {
  if (el) inputBar.value = el as InstanceType<typeof InputBar>
}

// The search field holds the conversation's latest question.
function latestQuestion(): string {
  const id = lastUserId.value
  return store.currentMessages.find(m => m.id === id)?.content ?? ''
}
// A new or different page starts at the top.
watch(
  () => store.currentId,
  () => {
    editingId.value = null
    input.value = latestQuestion()
    nextTick(() => messagesContainer.value?.scrollTo({ top: 0 }))
  },
  { immediate: true },
)

const SUGGESTIONS = [
  { tag: 'Clinical', text: "Datasets with at least 40 Parkinson's patients" },
  { tag: 'Clinical', text: "Show datasets with Alzheimer's disease participants" },
  { tag: 'Modality', text: 'List all resting-state fMRI datasets' },
  { tag: 'Multimodal', text: 'Find datasets with both structural and functional MRI' },
]

async function submit() {
  const q = input.value.trim()
  if (!q || rateLimitedUntil.value) return
  // The same question again while it is still loading: nothing to do.
  const msgs = store.currentMessages
  const lastIdx = msgs.map(m => m.role).lastIndexOf('user')
  if (lastIdx !== -1 && msgs[lastIdx].content === q && msgs[lastIdx + 1]?.loading) return
  input.value = q
  // sendQuestion opens a new page with the question and a loading answer
  // synchronously, then awaits the API.
  const pending = store.sendQuestion(q)
  try {
    await pending
  } catch (err) {
    if (err instanceof RateLimitError) {
      input.value = q // restore so the user doesn't lose their question
      startRateLimit(err)
      // A guest's day is used up: signing in gives a day of their own.
      if (err.guest && err.window === 'day')
        signInReason.value = err.shared ? SIGN_IN_FOR.guestCap : SIGN_IN_FOR.dailyLimit
    }
  }
}

// Clicking an earlier question makes its own box the search field, where it
// is on the page: no jump to the latest box.
function editQuestion(id: number) {
  editingId.value = id
  input.value = store.currentMessages.find(m => m.id === id)?.content ?? ''
  nextTick(() => inputBar.value?.focus({ preventScroll: true }))
}

function useSuggestion(s: string) {
  input.value = s
  nextTick(() => inputBar.value?.focus())
}

function selectConversation(id: number) {
  store.switchConversation(id)
  drawerOpen.value = false
}

function startNewConversation() {
  store.newConversation()
  input.value = ''
  drawerOpen.value = false
  nextTick(() => inputBar.value?.focus())
}

function relativeTime(iso: string): string {
  const diff = Date.now() - new Date(iso).getTime()
  const mins = Math.floor(diff / 60000)
  if (mins < 1) return 'just now'
  if (mins < 60) return `${mins}m ago`
  const hours = Math.floor(mins / 60)
  if (hours < 24) return `${hours}h ago`
  const days = Math.floor(hours / 24)
  if (days < 7) return `${days}d ago`
  return new Date(iso).toLocaleDateString()
}

onMounted(() => {
  // Older versions kept the login token in localStorage and in the URL.
  localStorage.removeItem('bids_eye_token')
  if (new URLSearchParams(window.location.search).has('token')) {
    history.replaceState({}, '', '/')
  }

  api
    .me()
    .then(() => {
      isLoggedIn.value = true
      void store.loadServerHistory()
    })
    .catch(() => {
      isLoggedIn.value = false
    })

  // A guest's /auth/me is refused on every page load: nothing to show then.
  window.addEventListener('bids-unauthorized', event => {
    const wasLoggedIn = isLoggedIn.value
    store.forgetServerHistory()
    isLoggedIn.value = false
    const path: string = (event as CustomEvent).detail?.path ?? ''
    // Guests are off on the server.
    if (path.startsWith('/query')) signInReason.value = SIGN_IN_FOR.search
    else if (path.startsWith('/history') && wasLoggedIn) signInReason.value = SIGN_IN_FOR.expired
  })
})
</script>

<template>
  <LoginView v-if="signInReason !== null" :reason="signInReason" @back="signInReason = null" />

  <div v-else class="flex flex-col h-full overflow-hidden bg-surface">
    <!-- ── Header bar ─────────────────────────────────────────────────── -->
    <header
      class="flex items-center gap-2 sm:gap-3 h-14 px-3 sm:px-5 border-b border-border bg-surface/90 backdrop-blur flex-shrink-0"
    >
      <button
        class="inline-flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-sm text-muted hover:bg-panel-soft hover:text-ink transition-colors"
        title="Search history"
        @click="drawerOpen = true"
      >
        <svg
          width="18"
          height="18"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          stroke-width="2"
          stroke-linecap="round"
          stroke-linejoin="round"
          aria-hidden="true"
        >
          <path d="M3 12a9 9 0 1 0 3-6.7" />
          <path d="M3 4v4h4" />
          <path d="M12 8v4l3 2" />
        </svg>
        <span class="hidden md:inline">History</span>
      </button>

      <button class="flex items-center gap-2.5 select-none" title="New search" @click="startNewConversation">
        <LogoMark :size="26" />
        <span class="text-[17px] font-semibold tracking-tight text-ink">BIDS-Eye</span>
      </button>

      <div class="flex-1" />

      <button
        v-if="store.currentMessages.length"
        class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium text-accent hover:bg-accent-soft transition-colors"
        @click="startNewConversation"
      >
        <svg
          width="16"
          height="16"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          stroke-width="2.2"
          stroke-linecap="round"
          aria-hidden="true"
        >
          <path d="M12 5v14M5 12h14" />
        </svg>
        <span class="hidden sm:inline">New search</span>
      </button>
      <a
        v-if="isLoggedIn === false"
        href="/api/auth/github"
        class="px-2.5 py-1.5 rounded-lg text-xs text-muted hover:bg-panel-soft hover:text-ink transition-colors"
      >
        Sign in with GitHub
      </a>
      <button
        v-else-if="isLoggedIn"
        class="p-2 rounded-lg text-muted hover:bg-panel-soft hover:text-ink transition-colors"
        title="Sign out"
        @click="logout"
      >
        <svg
          width="18"
          height="18"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          stroke-width="2"
          stroke-linecap="round"
          stroke-linejoin="round"
          aria-hidden="true"
        >
          <path d="M15 4h3a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-3" />
          <path d="M10 17l5-5-5-5" />
          <path d="M15 12H4" />
        </svg>
      </button>
    </header>

    <!-- ── History drawer ─────────────────────────────────────────────── -->
    <transition name="fade">
      <div v-if="drawerOpen" class="fixed inset-0 z-30 bg-ink/20" @click="drawerOpen = false" />
    </transition>
    <aside
      class="fixed top-0 left-0 z-40 h-full w-72 bg-panel border-r border-border flex flex-col transition-[transform,visibility] duration-200"
      :class="drawerOpen ? 'translate-x-0 shadow-xl visible' : '-translate-x-full invisible'"
    >
      <div class="flex items-center justify-between px-4 h-14 border-b border-border">
        <span class="text-sm font-semibold text-ink">Search history</span>
        <button class="p-2 -mr-2 rounded-lg text-muted hover:bg-panel-soft" title="Close" @click="drawerOpen = false">
          <svg
            width="18"
            height="18"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            stroke-width="2"
            stroke-linecap="round"
            aria-hidden="true"
          >
            <line x1="6" y1="6" x2="18" y2="18" />
            <line x1="6" y1="18" x2="18" y2="6" />
          </svg>
        </button>
      </div>

      <div class="p-3">
        <button
          class="w-full inline-flex items-center gap-2 text-sm font-medium px-3 py-2 rounded-lg border border-border hover:bg-accent-soft hover:border-accent/30 transition-colors text-accent"
          @click="startNewConversation"
        >
          <svg
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            stroke-width="2.2"
            stroke-linecap="round"
            aria-hidden="true"
          >
            <path d="M12 5v14M5 12h14" />
          </svg>
          New search
        </button>

        <div class="mt-3 px-1">
          <button
            type="button"
            role="switch"
            :aria-checked="store.rememberOnServer"
            :disabled="rememberBusy"
            class="w-full flex items-start gap-2.5 text-left disabled:opacity-60"
            @click="toggleRemember"
          >
            <span
              class="mt-0.5 flex-shrink-0 w-8 h-[18px] rounded-full transition-colors relative"
              :class="store.rememberOnServer ? 'bg-accent' : 'bg-border-input'"
              aria-hidden="true"
            >
              <span
                class="absolute top-0.5 left-0.5 w-3.5 h-3.5 rounded-full bg-white transition-transform"
                :class="store.rememberOnServer ? 'translate-x-3.5' : ''"
              />
            </span>
            <span class="text-sm text-ink leading-snug">Remember my searches and search results</span>
          </button>
          <p class="mt-1.5 text-xs text-muted leading-relaxed">
            <template v-if="store.rememberOnServer">
              Saved on our server under your GitHub account for {{ retentionText }}, so you find them in every browser
              you sign in from. Turning this off deletes them there.
            </template>
            <template v-else>
              Off: your history stays in this browser only. On: new searches are also saved on our server under your
              GitHub account for {{ retentionText }}.
            </template>
          </p>
          <p v-if="store.rememberError" class="mt-1.5 text-xs text-danger-ink" role="alert">
            {{ store.rememberError }}
          </p>
        </div>
      </div>

      <div class="flex-1 overflow-y-auto pb-2">
        <p v-if="!historyEntries.length" class="px-4 py-3 text-xs text-muted">No history yet</p>
        <div v-for="conv in historyEntries" :key="conv.id" class="group relative mx-2 mb-0.5">
          <button
            class="w-full text-left px-3 py-2 rounded-lg text-sm transition-colors flex flex-col gap-0.5 pr-7"
            :class="conv.id === store.currentId ? 'bg-accent-soft text-accent' : 'text-ink hover:bg-panel-soft'"
            @click="selectConversation(conv.id)"
          >
            <span class="truncate font-medium leading-snug">{{ conv.title }}</span>
            <span class="text-xs text-muted">{{ relativeTime(conv.createdAt) }}</span>
          </button>
          <button
            class="absolute right-1 top-1.5 w-7 h-7 inline-flex items-center justify-center rounded-md opacity-0 group-hover:opacity-100 focus-visible:opacity-100 text-muted hover:text-danger-ink hover:bg-danger-bg transition-all text-xs leading-none"
            title="Delete"
            @click.stop="store.deleteConversation(conv.id)"
          >
            ✕
          </button>
        </div>
      </div>
    </aside>

    <!-- ── Main ───────────────────────────────────────────────────────── -->
    <main ref="messagesContainer" class="flex-1 overflow-y-auto">
      <!-- Start page: the search box in the same column and style as above the
           results, so it stays in place when the first results come in. -->
      <div v-if="!store.currentMessages.length" class="max-w-6xl mx-auto px-4 sm:px-8 pt-12 sm:pt-24 pb-16">
        <div class="max-w-4xl">
          <h1 class="text-[1.875rem] sm:text-[2.375rem] font-semibold tracking-tight leading-[1.15] text-ink">
            Find BIDS datasets on OpenNeuro, using semantic search.
          </h1>
          <p class="mt-4 text-base text-muted max-w-3xl leading-relaxed">
            Describe the data you need in plain language. The search matches by meaning, not by exact keywords or filter
            fields, so you can put several criteria in one sentence.
          </p>

          <div class="mt-8">
            <InputBar
              ref="inputBar"
              v-model="input"
              :rate-limited-until="rateLimitedUntil"
              :rate-limit-window="rateLimitWindow"
              :rate-limit-count="rateLimitCount"
              :rate-limit-guest="rateLimitGuest"
              :rate-limit-shared="rateLimitShared"
              :countdown="countdownDisplay"
              placeholder="e.g. resting-state fMRI in adolescents with ADHD"
              @submit="submit"
            />
            <CatalogueNote />
          </div>

          <div class="mt-10">
            <p class="text-sm font-medium text-ink mb-3">Try one of these</p>
            <div class="grid sm:grid-cols-2 gap-3">
              <button
                v-for="s in SUGGESTIONS"
                :key="s.text"
                class="group text-left flex items-start gap-3 px-4 py-3.5 rounded-xl border border-border bg-panel hover:border-border-input hover:shadow-sm transition"
                @click="useSuggestion(s.text)"
              >
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  stroke-width="2.2"
                  stroke-linecap="round"
                  class="mt-0.5 flex-shrink-0 text-muted-soft group-hover:text-ink"
                  aria-hidden="true"
                >
                  <circle cx="11" cy="11" r="6.5" />
                  <path d="m20 20-4.2-4.2" />
                </svg>
                <span class="flex flex-col gap-1">
                  <span class="text-[15px] font-medium text-ink leading-snug">{{ s.text }}</span>
                  <span class="text-xs text-muted-soft">{{ s.tag }}</span>
                </span>
              </button>
            </div>
          </div>
        </div>
      </div>

      <!-- Results thread -->
      <div v-else class="thread max-w-6xl mx-auto px-4 sm:px-8 pt-8 pb-10 flex flex-col">
        <MessageBubble v-for="msg in store.currentMessages" :key="msg.id" :message="msg" @edit="editQuestion(msg.id)">
          <template v-if="msg.id === queryBarId" #query>
            <InputBar
              :ref="setQueryBar"
              v-model="input"
              :rate-limited-until="rateLimitedUntil"
              :rate-limit-window="rateLimitWindow"
              :rate-limit-count="rateLimitCount"
              :rate-limit-guest="rateLimitGuest"
              :rate-limit-shared="rateLimitShared"
              :countdown="countdownDisplay"
              placeholder="Describe the datasets you need"
              @submit="submit"
            />
          </template>
        </MessageBubble>
      </div>
    </main>
  </div>

  <CookieBanner />
</template>

<style scoped>
.fade-enter-active,
.fade-leave-active {
  transition: opacity 0.2s;
}
.fade-enter-from,
.fade-leave-to {
  opacity: 0;
}
</style>
