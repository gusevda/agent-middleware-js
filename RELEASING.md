# Releasing

Releases are published to npm by the `Release` workflow
([`.github/workflows/release.yml`](.github/workflows/release.yml)) through npm trusted
publishing (OIDC) with provenance. No npm token exists anywhere.

## How the workflow works

- **Build job** (`permissions: contents: read`): installs the locked dependencies (no
  dependency runs an install script), checks that a `vX.Y.Z` tag matches the `version` in
  `package.json`, runs Biome, the type check, the tests, the build and the package lint, runs
  `pnpm pack`, and uploads the tarball as the `package-tarball` workflow artifact.
- **Publish job**: the only job with `id-token: write`. It runs in the `npm` GitHub
  environment, which waits for the maintainer's approval. It checks out nothing, installs no
  dependencies and runs no project code: it sets up Node 24.24.0, which bundles npm 11.21.3
  (trusted publishing needs Node 22.14 or later and npm 11.5.1 or later; the job checks
  both and fetches no other npm release), downloads the tarball and runs
  `npm publish <tarball> --provenance`.

The workflow runs on every pushed `v*` tag. It can also be started by hand
(`workflow_dispatch`) on any branch; that runs only the build job, as a dry run, and the
tarball can be downloaded from the run's artifacts.

## One-time setup

Do these in order.

1. **Publish `0.1.0` by hand.** npm requires the package to exist before a trusted publisher
   can be configured. Set `version` to `0.1.0`, start the `Release` workflow by hand on that
   branch (`gh workflow run release.yml --ref <branch>`), download the `package-tarball`
   artifact from the run (`gh run download <run-id> --name package-tarball`), and publish that
   tarball from your own machine with 2FA. Log in with a temporary npm user config, so no
   token is written to your `~/.npmrc`; the subshell logs out and deletes the temporary
   config on exit, even if publishing fails. If the login fails or is cancelled, nothing is
   published:

   ```sh
   (
     tmp="$(mktemp -d)"
     export NPM_CONFIG_USERCONFIG="$tmp/npmrc"
     trap 'npm logout; rm -rf "$tmp"' EXIT
     npm login && npm publish agent-middleware-0.1.0.tgz
   )
   ```
2. **Configure the npm trusted publisher.** On npmjs.com, in the package's settings, add a
   trusted publisher for GitHub Actions bound to the repository `gusevda/agent-middleware-js`,
   the workflow file `release.yml` and the environment `npm`.
3. **Disallow tokens.** In the package's publishing access settings, choose "Require
   two-factor authentication and disallow tokens".
4. ~~Create the `npm` environment with the maintainer as required reviewer.~~ Done
   2026-12-17: `npm` environment, required reviewer @gusevda, deployments only from `v*`
   tags.
5. ~~Add a tag ruleset so only the maintainer can create `v*` tags.~~ Done 2026-12-17:
   ruleset `protect-release-tags` (create, update, delete and force-push on `refs/tags/v*`
   restricted; maintainer bypass), matching the Python repo.

## Each release

1. Set `version` in `package.json` on `main` to the new version.
2. Push the tag `vX.Y.Z` for that commit.
3. Approve the `npm` environment deployment when the build job has passed.
