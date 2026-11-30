import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],

  optimizeDeps: {
    // MapLibre spawns a web worker. Vite's dependency pre-bundling rewrites the
    // import but does not emit the worker chunk, so the worker 404s at
    // /node_modules/.vite/deps/maplibre-gl-worker.mjs. The failure is silent — no
    // console error, no map 'error' event — and only shows up as GeoJSON sources
    // that never finish loading, because raster tiles do not need the worker and
    // keep working. Excluding maplibre-gl from pre-bundling lets it resolve its own
    // worker from source.
    exclude: ['maplibre-gl'],
  },

  server: {
    port: 5173,
    strictPort: true,
  },
})
