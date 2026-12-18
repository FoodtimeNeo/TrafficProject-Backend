import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const TRAFFIC = 'http://127.0.0.1:8080'
const SANDBOX = 'http://127.0.0.1:8000'

// Dev: /api and /ws are same-origin with yolobase (as in production where yolobase serves dist/).
// The sandbox control plane is reached via /sandbox-api and /sandbox-ws.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': { target: TRAFFIC, changeOrigin: true },
      '/ws': { target: TRAFFIC.replace('http', 'ws'), ws: true },
      '/sandbox-api': { target: SANDBOX, changeOrigin: true, rewrite: (p) => p.replace(/^\/sandbox-api/, '') },
      '/sandbox-ws': { target: SANDBOX.replace('http', 'ws'), ws: true, rewrite: (p) => p.replace(/^\/sandbox-ws/, '/ws') },
    },
  },
  build: {
    chunkSizeWarningLimit: 1200,
  },
})
