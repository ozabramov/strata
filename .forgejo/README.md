# This fork on Forgejo

This repository is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata). The upstream project
lives on GitHub: its issues, pull requests, releases, installers and container images are there, and every
GitHub link in the docs is still right.

The fork itself lives on a self-hosted Forgejo. Its copy on GitHub is a backup that Forgejo overwrites on
every push, so nothing is pushed to GitHub directly, and GitHub Actions is off there.

| Remote | Address | Use |
| --- | --- | --- |
| `origin` | the Forgejo repository | all work on the fork: branches, pull requests, CI |
| `upstream` | `github.com/Niko1221/Strata` | fetch new releases; a change for upstream is proposed there |
| `github` | the fork's backup on GitHub | read only |

## CI here

Forgejo runs the workflows in `.forgejo/workflows/` and, because that folder exists, ignores
`.github/workflows/`. Each file is a copy of the upstream workflow of the same name. The differences are
the runner (`[self-hosted, linux, tct]` in place of `ubuntu-latest`) and the workflow's own path in its
`paths` filter.

| Upstream workflow | Here | Why |
| --- | --- | --- |
| `title-area.yml` | copied | shell only |
| `scripts-test.yml` | copied | Node test of the bot scripts |
| `terminal-minimal-server.yml` | copied | Python, Linux |
| `terminal-portable-monitor.yml` | copied, Linux only | there is no Windows runner |
| `metal-build.yml` | not copied | needs a macOS 26 runner |
| `intake.yml`, `reopen.yml` | not copied | upstream's issue bot; it calls the GitHub API |
| `docker-images.yml` | not copied | publishes upstream's images to `ghcr.io/niko1221` |

The workflows read no secrets and no variables.

When upstream changes one of the copied workflows, copy the change here. A branch that does not carry
`.forgejo/workflows/` falls back to `.github/workflows/`, whose jobs ask for runners that do not exist
here and stay queued; cancel those runs.
