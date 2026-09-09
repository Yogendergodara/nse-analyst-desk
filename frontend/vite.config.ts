import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Where the API lives. `localhost` is right when both run on your machine and
// wrong inside a container, where localhost is the container itself — so the
// compose file sets VITE_API_TARGET to the backend service name.
const target = process.env.VITE_API_TARGET ?? 'http://localhost:8000'

export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      // The service worker (GAPS F-4) is a second entry point, not an asset
      // pulled in by index.html - `Settings.tsx` registers it directly by
      // path, and only worked because Vite's dev server can serve a raw
      // `.ts` file under /src/. A production build never emitted it at all:
      // `dist/` had no sw.*, so `serviceWorker.register()` 404'd and every
      // push subscription silently failed in the one build that matters.
      input: {
        main: fileURLToPath(new URL('./index.html', import.meta.url)),
        sw: fileURLToPath(new URL('./src/sw.ts', import.meta.url)),
      },
      output: {
        // A service worker's scope is its own directory by default, so it has
        // to land at the site root, not hashed inside assets/ - a scope of
        // /assets/ would mean it can never control the pages that need it.
        entryFileNames: (chunk) => (chunk.name === 'sw' ? 'sw.js' : 'assets/[name]-[hash].js'),
      },
    },
  },
  server: {
    port: 5173,
    // Bind all interfaces so the port mapping reaches the dev server. Without
    // it Vite listens on localhost inside the container and the host sees a
    // refused connection, which looks like the server failing to start.
    host: true,
    // Bind-mounted source over a Windows filesystem does not deliver inotify
    // events to Linux containers, so file changes are missed entirely. Polling
    // is slower but it is the difference between hot reload working and not.
    // `ignored` keeps the poll from also stat()-ing node_modules/.git on every
    // tick - each stat crosses the WSL9p/DrvFs boundary into the Windows host,
    // which is the actually slow part, not the interval math.
    watch: {
      usePolling: true,
      interval: 300,
      ignored: ['**/node_modules/**', '**/.git/**'],
    },
    // Transforms App and every top-level page at server startup instead of on
    // first request. Without this, the *first* navigation to each page pays a
    // cold esbuild-transform cost on top of the slow polling round-trip above
    // - exactly what a fresh tab hitting /dashboard right after a source edit
    // was waiting on.
    warmup: {
      clientFiles: ['./src/main.tsx', './src/App.tsx', './src/pages/*.tsx'],
    },
    proxy: {
      '/api': target,
      '/ws': { target: target.replace(/^http/, 'ws'), ws: true },
    },
  },
})
