import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import { fileURLToPath } from 'url'
import path from 'path'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const rootDir = path.resolve(__dirname, '..')

export default defineConfig(({ mode }) => {
  const parentEnv = loadEnv(mode, rootDir, ['VITE_', 'LAN_VIDEO_'])
  const localEnv = loadEnv(mode, __dirname, ['VITE_', 'LAN_VIDEO_'])
  const merged = { ...parentEnv, ...localEnv }

  return {
    envPrefix: ['VITE_', 'LAN_VIDEO_'],
    define: {
      'import.meta.env.LAN_VIDEO_IP': JSON.stringify(merged.LAN_VIDEO_IP || merged.VITE_LAN_VIDEO_IP || ''),
      'import.meta.env.LAN_VIDEO_PORT': JSON.stringify(merged.LAN_VIDEO_PORT || merged.VITE_LAN_VIDEO_PORT || ''),
      'import.meta.env.LAN_VIDEO_DIR': JSON.stringify(merged.LAN_VIDEO_DIR || merged.VITE_LAN_VIDEO_DIR || ''),
      'import.meta.env.VITE_LAN_VIDEO_IP': JSON.stringify(merged.VITE_LAN_VIDEO_IP || merged.LAN_VIDEO_IP || ''),
      'import.meta.env.VITE_LAN_VIDEO_PORT': JSON.stringify(merged.VITE_LAN_VIDEO_PORT || merged.LAN_VIDEO_PORT || ''),
      'import.meta.env.VITE_LAN_VIDEO_DIR': JSON.stringify(merged.VITE_LAN_VIDEO_DIR || merged.LAN_VIDEO_DIR || ''),
    },
    plugins: [react()],
    server: {
      watch: {
        ignored: ['**/public/keyframes/**']
      }
    },
    build: {
      emptyOutDir: false
    }
  }
})


