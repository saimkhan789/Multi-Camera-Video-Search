import { spawn, spawnSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const frontendDir = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const projectDir = resolve(frontendDir, '..')
const windows = process.platform === 'win32'
const python = join(projectDir, '.venv', windows ? 'Scripts' : 'bin', windows ? 'python.exe' : 'python')
const vite = join(frontendDir, 'node_modules', 'vite', 'bin', 'vite.js')

for (const [name, path] of [['Python environment', python], ['Vite', vite]]) {
  if (!existsSync(path)) {
    console.error(`${name} not found at ${path}`)
    process.exit(1)
  }
}

const processes = [
  {
    name: 'backend',
    child: spawn(python, ['-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1', '--port', '8000'], {
      cwd: projectDir,
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
      stdio: 'inherit',
    }),
  },
  {
    name: 'frontend',
    child: spawn(process.execPath, [vite, '--host', '127.0.0.1'], {
      cwd: frontendDir,
      stdio: 'inherit',
    }),
  },
]

let stopping = false

function shutdown(code = 0) {
  if (stopping) return
  stopping = true
  for (const { child } of processes) {
    if (child.exitCode !== null || child.signalCode !== null) continue
    if (windows) {
      spawnSync('taskkill', ['/pid', String(child.pid), '/T', '/F'], { stdio: 'ignore' })
    } else {
      child.kill('SIGTERM')
    }
  }
  process.exitCode = code
}

for (const { name, child } of processes) {
  child.on('error', (error) => {
    console.error(`Failed to start ${name}: ${error.message}`)
    shutdown(1)
  })
  child.on('exit', (code, signal) => {
    if (stopping) return
    console.error(`${name} stopped${signal ? ` (${signal})` : ` with code ${code}`}`)
    shutdown(code ?? 1)
  })
}

process.on('SIGINT', () => shutdown(0))
process.on('SIGTERM', () => shutdown(0))
process.on('SIGHUP', () => shutdown(0))
