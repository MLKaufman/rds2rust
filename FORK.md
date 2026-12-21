# About this fork

This is [MLKaufman/rds2rust](https://github.com/MLKaufman/rds2rust), a
maintained fork of [andrewwbutler/rds2rust](https://github.com/andrewwbutler/rds2rust)
("upstream"). It follows upstream closely and carries a small set of fixes on
top of it, mainly so that read-then-write round trips of real single-cell
objects (Seurat, SingleCellExperiment) load back in R as `identical()` to the
input. Downstream projects (refmat-rs, scobsplore) depend on it through git.

The fork is not published to crates.io; `rds2rust` on crates.io is upstream.

## Branches

- `main`: upstream's `main` plus the fork's own changes. It is the branch to
  depend on and the only one that is tagged. It is never rebased or
  force-pushed, because downstream lockfiles pin its commits.
- Topic branches (`fix-...`, `feat-...`): one change each, merged into `main`
  through a pull request on this fork.

## Fork changes

Changes the fork carries that upstream does not have yet. Remove an entry
once upstream has the change (after the merge that brings it in).

| Change | Fork version | Sent upstream |
| --- | --- | --- |
| Round-trip fidelity: no bogus S4 slots, correct writer REFSXP indices, environment attributes kept, R's attribute order | 0.3.1+fork.1 | not yet |

## Versions and tags

Each fork release is built on an upstream release and numbered after it:

| | Form | Example |
| --- | --- | --- |
| `version` in `Cargo.toml` | `<upstream>+fork.<n>` | `0.3.1+fork.1` |
| Git tag | `v<upstream>-fork.<n>` | `v0.3.1-fork.1` |
| CHANGELOG heading | `## [<upstream>+fork.<n>] - <date>` | `## [0.3.1+fork.1] - 2026-12-20` |

- `<upstream>` is the upstream version the fork is based on.
- `<n>` starts at 1 and goes up with each fork release on the same upstream
  version. It goes back to 1 when the fork picks up a new upstream release.
- The Cargo version uses `+` (semver build metadata) so it still counts as
  plain `0.3.1` for version requirements; a pre-release suffix (`-fork.1`)
  would make Cargo treat it as older than `0.3.1` and skip it for `"0.3"`.
- The tag uses `-` because `+` is awkward in URLs and shells.

Depend on a release by tag:

```toml
[dependencies]
rds2rust = { git = "https://github.com/MLKaufman/rds2rust", tag = "v0.3.1-fork.1" }
```

## Pulling in upstream changes

Do this when upstream makes a release (or has fixes the fork needs):

```bash
git remote add upstream https://github.com/andrewwbutler/rds2rust.git   # once
git fetch upstream --tags
git switch -c sync-upstream-<version> main
git merge upstream/main          # merge, never rebase: main is pinned downstream
```

Then:

1. Resolve conflicts. In `Cargo.toml` take upstream's version and add the next
   `+fork.<n>` (back to `+fork.1` for a new upstream release). In
   `CHANGELOG.md` keep upstream's entries and the fork's entries, newest first.
2. Drop fork changes upstream now has from the table above.
3. Generate the R test data and run the checks:

   ```bash
   Rscript tests/generate_test_data.R
   cargo test
   cargo clippy --all-targets
   ```

4. Open a pull request into `main` on this fork, merge it, then tag (below).

If upstream has not released but `main` moved, the merge works the same; keep
the fork's version as is until the next fork release.

## Making a fork release

After the changes are merged into `main`:

1. Make sure `Cargo.toml` has the new version and `CHANGELOG.md` has a heading
   for it (move entries out of `[Unreleased]`). Do this in the pull request
   when possible, so `main` never needs a separate version commit.
2. Tag the merge commit and push the tag:

   ```bash
   git switch main && git pull
   git tag -a v0.3.1-fork.1 -m "rds2rust 0.3.1+fork.1"
   git push origin v0.3.1-fork.1
   ```

3. Optionally, create a GitHub release from the tag with the CHANGELOG entry.
4. Update downstream projects to the new tag.

Upstream's own tags (`v0.3.1`, ...) come with `git fetch upstream --tags`;
they are not pushed to this fork, so fork tags are always the `-fork.<n>` ones.
