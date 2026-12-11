# Changelog

All notable changes to Vedana are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once a first tagged release is cut.

Sections used per release:

- **Added** — new features.
- **Changed** — changes in existing functionality.
- **Deprecated** — soon-to-be-removed features.
- **Removed** — removed features.
- **Fixed** — bug fixes.
- **Security** — security fixes and improvements.

> Vedana is a monorepo. We version the project as a whole (single tag covering all packages). Per-package versioning may be introduced later if it becomes painful — until then, the version in this file is the version of the whole repository.

## [Unreleased]

<!--
Add your changes here. Each entry should be one line and reference the affected package(s) in parens, e.g.:

### Added
- (vedana-core) support for custom vector store backends.

### Fixed
- (jims-api) correct 401 response format.
-->

### Fixed
- (apps/vedana, apps/stell) `docker-compose.yml`: Postgres data is now kept on the `postgres_data` volume and survives `docker compose down`; previously `PGDATA` sat on an anonymous volume that was replaced on every container re-creation (#51).

---

> **Note on history.** Releases prior to the first public tag (planned: `v0.1.0`) used an internal calver-style versioning in `apps/vedana/CHANGELOG.md` (`# 2025.11.25-dev.26`, etc.). That history is preserved in [`apps/vedana/CHANGELOG.md`](apps/vedana/CHANGELOG.md) for reference but is not migrated entry-by-entry into this file. Once the first public version is tagged, all subsequent changes will be tracked here in Keep a Changelog form.
