export default defineNuxtConfig({
  modules: ['@nuxt/ui'],
  css: ['~/assets/css/main.css'],
  runtimeConfig: {
    public: {
      apiBase: 'http://localhost:8000/api/v1',
      supabaseUrl: '',
      supabasePublishableKey: ''
    }
  },
  typescript: { strict: true }
})
