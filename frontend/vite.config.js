import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({mode}) => {
  const env = loadEnv(mode, process.cwd(), '')
  const target = env.API_BASE_URL || 'http://127.0.0.1:8000/api/v1'
  const proxy = {'/api/v1': {target, changeOrigin:true, rewrite:path => path.slice(7)}}
  return { plugins:[react()], server:{proxy}, preview:{proxy} }
})
