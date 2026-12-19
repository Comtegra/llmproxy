# Releasing llmproxy

This page is for llmproxy maintainers who want a change to run in production.

## How production picks the image

Production runs an image pinned to a release tag, for example
`ghcr.io/comtegra/llmproxy:1.15.0`, with `imagePullPolicy: IfNotPresent`. The
tag is set in the production Deployment manifest (`080-llmproxy.yaml` in the
cluster configuration repository, not in this repository).

Because of that:

- A merge to `master` does not deploy anything to production.
- `kubectl rollout restart` starts new pods on the same image. It does not pull a newer build.
- Only a change of the tag in the production manifest deploys a new version.

## Version numbers

- Use plain semver without a `v` prefix: `1.16.0`, not `v1.16.0`.
- Tag a commit on `master`.
- Never move, delete or reuse a release tag that was pushed. If a release is broken, release a new version.
- The package version in `pyproject.toml` and `generator_version` in provenance come from the release tag when the image is built, so there is no manual version bump.

## Release a new version

1. Merge the changes to `master`.
2. Create a GitHub release with a new tag on `master`, for example `1.16.0`.
   The tag push starts the `image.yml` workflow, which builds and pushes
   `ghcr.io/comtegra/llmproxy:<tag>`.
3. Check that the workflow run for the tag passed and that the image exists:

   ```sh
   docker manifest inspect ghcr.io/comtegra/llmproxy:<tag>
   ```

4. In the cluster configuration repository, set the new tag in
   `080-llmproxy.yaml` (`image: ghcr.io/comtegra/llmproxy:<tag>`) through a
   merge request to `main`.
5. Put the merged `080-llmproxy.yaml` on the machine where you run `kubectl`
   for the production cluster. Compare and apply the manifest:

   ```sh
   kubectl diff -f 080-llmproxy.yaml
   kubectl apply -f 080-llmproxy.yaml
   ```

   The diff must show only the image change of the `llmproxy` Deployment.
6. Wait for the rollout and check the running image:

   ```sh
   kubectl -n <namespace> rollout status deploy/llmproxy --timeout=10m
   kubectl -n <namespace> get deploy llmproxy -o jsonpath='{.spec.template.spec.containers[*].image}'
   ```

## Roll back

Set the previous tag in `080-llmproxy.yaml` through a merge request, then
repeat steps 5 and 6 of the release procedure. The previous image stays in GHCR, because tags
are never reused.
