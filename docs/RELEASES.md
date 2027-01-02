# Releases

Each [GitHub release](https://github.com/darshi1337/chopstick-rl/releases) has
three files:

| File | What it is |
|---|---|
| `chopstick_rl-<version>-py3-none-any.whl` | Python wheel |
| `chopstick_rl-<version>.tar.gz` | Python source distribution |
| `SHA256SUMS` | SHA-256 checksums of the two files above |

All three have a signed
[build provenance attestation](https://docs.github.com/en/actions/concepts/security/artifact-attestations).
GitHub also adds "Source code" archives to every release. It creates those on
request, so they are not in `SHA256SUMS` and have no attestation.

## Verify a download

The attestation shows that this repository's release workflow produced the file
from the given tag. The checksum shows that the file matches the manifest. If
either check fails, do not install the file. Report it through
[SECURITY.md](../SECURITY.md).

The commands below use `v0.1.0`. Replace it with the release you want. They need
the [GitHub CLI](https://cli.github.com/), signed in with `gh auth login`.

Download the files:

```bash
gh release download v0.1.0 --repo darshi1337/chopstick-rl --dir chopstick-release
cd chopstick-release
```

Check the provenance of the manifest:

```bash
gh attestation verify SHA256SUMS --repo darshi1337/chopstick-rl \
  --signer-workflow darshi1337/chopstick-rl/.github/workflows/release.yml \
  --source-ref refs/tags/v0.1.0
```

Then check the files against it. On Linux:

```bash
sha256sum --check SHA256SUMS
```

On macOS:

```bash
shasum -a 256 --check SHA256SUMS
```

On Windows PowerShell:

```powershell
Get-Content SHA256SUMS | ForEach-Object {
  $hash, $name = $_ -split '  '
  if ((Get-FileHash $name -Algorithm SHA256).Hash -ne $hash) { throw "Checksum mismatch: $name" }
  "${name}: OK"
}
```

If you downloaded only the wheel, run `gh attestation verify` on the wheel
itself. That covers its checksum too.

## Publish a release

1. Set `version` in `python/pyproject.toml` and merge it to `main`.
2. Tag that commit with the same version and push the tag:

   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```

[`release.yml`](../.github/workflows/release.yml) then:

1. Runs the test suite, builds the wheel and sdist once, and writes
   `SHA256SUMS`.
2. Checks the manifest and installs each file in its own clean environment, then
   runs the smoke test there.
3. Attests the files and uploads them to a draft release.
4. Downloads the draft's files, checks their checksums and attestations, and
   publishes the release.

The run stops if the tag does not match the package version, a file is missing or
unexpected, or a checksum does not match. The release stays a draft until the last
step.
If the run fails after it created the draft, delete the draft before you run the
job again.

Signing uses a short-lived certificate that GitHub issues to the job. There is no
signing key to store or rotate.

To check a local build:

```bash
uv build --project python
python/.venv/bin/python scripts/release_checksums.py write python/dist
python/.venv/bin/python scripts/release_checksums.py verify python/dist
```
