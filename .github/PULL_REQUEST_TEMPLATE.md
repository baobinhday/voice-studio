## Summary

<!-- Briefly describe what this PR changes and why. -->

## Type of Change

- [ ] Bug fix
- [ ] New feature / enhancement
- [ ] Model driver / Adapter SDK change
- [ ] Documentation / build / CI

## Verification

- [ ] `npm run lint:engine` (`ruff check .`)
- [ ] `npm run test:engine` (`pytest`)
- [ ] `npm run build:desktop` (`tsc --noEmit && vite build`)
- [ ] `npm run check:rust` & `npm run check:mcp-bridge`

## Architecture & Security Checklist

- [ ] Respects 3-tier boundaries (Rust OS-native I/O, React/Web Audio UI, Python isolated `uv` workers)
- [ ] No ML runtimes imported inside the main FastAPI orchestrator process
- [ ] No sensitive paths, API keys, or unapproved remote-code execution introduced
