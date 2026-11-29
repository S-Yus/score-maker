# Infrastructure & Base Image Licenses

This document lists the container base images, system packages, and infrastructure tools configured by `infra/`, `docker-compose.yml`, and `Makefile`.

## Container Base Images

| Image | Upstream Project | License | Notes |
| :--- | :--- | :--- | :--- |
| `python:3.11-slim-bookworm` | Python & Debian 12 (Bookworm) | PSF-2.0 (Python) + Debian DFSG-free packages | Official Docker Python image. Contains minimal Debian userspace. |
| `node:22-bookworm-slim` | Node.js & Debian 12 (Bookworm) | MIT (Node.js) + Debian DFSG-free packages | Official Docker Node.js image for Next.js build and runtime. |
| `redis:7-alpine` | Redis & Alpine Linux | RSALv2 / SSPLv1 (Redis 7.4+) or BSD-3-Clause (Redis <=7.2); MIT/GPL (Alpine) | Note: Redis 7.4+ uses dual RSALv2/SSPLv1 licensing; review if offering as a managed SaaS. Pinning `redis:7.2-alpine` or replacing with Valkey (BSD-3-Clause) is an option for strict OSI compliance. |

## System Packages Installed in Dockerfiles

| Package | Where Installed | License | How Used |
| :--- | :--- | :--- | :--- |
| `lilypond` | `Dockerfile.api`, `Dockerfile.worker` | GPL-3.0-or-later | Invoked as an external CLI subprocess (`lilypond`) to compile `.ly` files into `.pdf`; not linked into Python code. |
| `ffmpeg` | `Dockerfile.api`, `Dockerfile.worker` | LGPL-2.1-or-later / GPL-2.0-or-later (Debian build) | Invoked as an external CLI/decoder for audio format conversion. |
| `libsndfile1` | `Dockerfile.api`, `Dockerfile.worker` | LGPL-2.1-or-later | Shared library used by `soundfile` for WAV/FLAC I/O. |
| `curl` | `Dockerfile.api`, `Dockerfile.worker` | curl License (MIT-like) | Used for container `HEALTHCHECK` probes. |
| `git` | `Dockerfile.worker` | GPL-2.0-only | Build/runtime utility for optional VCS-hosted packages. |

## Build & Orchestration Tooling

| Tool / Spec | License | Notes |
| :--- | :--- | :--- |
| `docker/dockerfile:1` | Apache-2.0 | BuildKit Dockerfile frontend syntax. |
| Docker Compose (`docker-compose.yml`, `infra/docker-compose.gpu.yml`) | Apache-2.0 (Compose Spec / CLI) | Service orchestration configuration. |
| GNU Make (`Makefile`) | GPL-3.0-or-later (tool itself) | Developer task runner; `Makefile` itself is project-owned. |
