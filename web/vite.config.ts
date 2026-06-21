import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // Bind to all interfaces so the dev server is reachable over your local network
    // from your MacBook (e.g. http://<host-tailscale-name>:5173).
    host: true,
    port: 5173,
    proxy: {
      '/v1': {
        target: 'http://localhost:8765',
        changeOrigin: true,
      },
      '/health': {
        target: 'http://localhost:8765',
        changeOrigin: true,
      },
    },
  },
})
