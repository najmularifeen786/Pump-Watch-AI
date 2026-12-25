import { defineConfig } from '@playwright/test'
import { resolve } from 'node:path'
export default defineConfig({
  testDir:'./tests', workers:1, timeout:90000, expect:{timeout:25000},
  use:{baseURL:'http://127.0.0.1:5173', channel:process.env.BROWSER_CHANNEL || 'chrome'},
  webServer:[
    {command:'..\\.venv\\Scripts\\python.exe -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000',
     env:{PYTHONPATH:[resolve('..'),resolve('../src')].join(';')},url:'http://127.0.0.1:8000/api/v1/health',timeout:120000},
    {command:'npm run dev -- --host 127.0.0.1 --strictPort',url:'http://127.0.0.1:5173',timeout:120000}
  ]
})
