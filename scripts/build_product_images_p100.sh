#!/usr/bin/env bash
# PURPOSE: Build gallery-app and gallery-worker exactly once on the authorized P100 host.
# WHEN: Run only after consolidated static and Python validation passes.
# MAINTAIN: Keep proxy use build-scoped, outputs immutable, and evidence complete.
# DO NOT: Push, publish, rebuild on RTX, change system proxy, or search outside the allowed build root.
set -Eeuo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: build_product_images_p100.sh SOURCE_DIR VERSION" >&2
  exit 2
fi

SOURCE_DIR="$(realpath "$1")"
VERSION="$2"
ALLOWED_ROOT="${GALLERY_P100_BUILD_ROOT:?set the authorized P100 build root}"
ALLOWED_ROOT="$(realpath "$ALLOWED_ROOT")"

if [[ ! "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][a-z0-9.-]+)?$ ]]; then
  echo "invalid release version" >&2
  exit 2
fi
if [[ ! -d "$SOURCE_DIR/.git" && ! -f "$SOURCE_DIR/.git" ]]; then
  echo "source directory is not a Git worktree" >&2
  exit 2
fi

BUILD_DIR="$ALLOWED_ROOT/$VERSION"
case "$(realpath -m "$BUILD_DIR")" in
  "$ALLOWED_ROOT"/*) ;;
  *) echo "build directory escapes the authorized root" >&2; exit 2 ;;
esac
if [[ -e "$BUILD_DIR/release-manifest.json" ]]; then
  echo "release evidence already exists; refusing to rebuild" >&2
  exit 3
fi

mkdir -p "$BUILD_DIR" "$ALLOWED_ROOT/cache/app" "$ALLOWED_ROOT/cache/worker"
LOG="$BUILD_DIR/build.log"
exec > >(tee -a "$LOG") 2>&1

PROXY_URL="http://192.168.1.15:52353"
# PROXY_PREFLIGHT_MARKER: This is the only proxy availability probe in this script.
if ! curl --connect-timeout 3 --max-time 3 --silent --output /dev/null "$PROXY_URL/"; then
  echo "P100 proxy preflight failed; direct network fallback is forbidden" >&2
  exit 42
fi

python "$SOURCE_DIR/scripts/verify_universal_wheelhouse.py" \
  --manifest "$SOURCE_DIR/requirements/universal-wheelhouse.json" \
  --wheelhouse "$SOURCE_DIR/wheelhouse/universal"

BUILDER="gallery-product-${VERSION//[^a-zA-Z0-9]/-}"
docker buildx create \
  --name "$BUILDER" \
  --driver docker-container \
  --driver-opt "env.HTTP_PROXY=$PROXY_URL" \
  --driver-opt "env.HTTPS_PROXY=$PROXY_URL" \
  --use
docker buildx inspect "$BUILDER" --bootstrap

build_image() {
  local product="$1"
  local dockerfile="$2"
  local archive="$3"
  local cache_dir="$4"
  local tag="gallery-${product#gallery-}:$VERSION"
  local cache_from=()
  local latest_cache
  latest_cache="$(find "$cache_dir" -mindepth 1 -maxdepth 1 -type d -print | sort | tail -n 1)"
  if [[ -n "$latest_cache" ]]; then
    cache_from=(--cache-from "type=local,src=$latest_cache")
  fi
  HTTP_PROXY="$PROXY_URL" HTTPS_PROXY="$PROXY_URL" BUILDKIT_PROGRESS=plain \
    docker buildx build \
      --builder "$BUILDER" \
      --file "$SOURCE_DIR/$dockerfile" \
      --tag "$tag" \
      --label "org.opencontainers.image.version=$VERSION" \
      --label "org.opencontainers.image.revision=$(git -C "$SOURCE_DIR" rev-parse HEAD)" \
      --build-arg "HTTP_PROXY=$PROXY_URL" \
      --build-arg "HTTPS_PROXY=$PROXY_URL" \
      "${cache_from[@]}" \
      --cache-to "type=local,dest=$cache_dir/$VERSION,mode=max" \
      --attest type=sbom \
      --output "type=oci,dest=$BUILD_DIR/$archive" \
      "$SOURCE_DIR"
  docker load --input "$BUILD_DIR/$archive"
  docker image inspect "$tag" > "$BUILD_DIR/$product.image-inspect.json"
  docker history --no-trunc "$tag" > "$BUILD_DIR/$product.history.txt"
  docker sbom --format spdx-json "$tag" > "$BUILD_DIR/$product.sbom.spdx.json"
}

build_image "gallery-app" "docker/app.Dockerfile" "app.oci.tar" "$ALLOWED_ROOT/cache/app"
build_image "gallery-worker" "docker/worker-cuda12-universal.Dockerfile" "worker.oci.tar" "$ALLOWED_ROOT/cache/worker"

APP_ID="$(docker image inspect --format '{{.Id}}' "gallery-app:$VERSION")"
WORKER_ID="$(docker image inspect --format '{{.Id}}' "gallery-worker:$VERSION")"
APP_ARCHIVE_SHA="$(sha256sum "$BUILD_DIR/app.oci.tar" | cut -d' ' -f1)"
WORKER_ARCHIVE_SHA="$(sha256sum "$BUILD_DIR/worker.oci.tar" | cut -d' ' -f1)"

jq -n \
  --arg version "$VERSION" \
  --arg revision "$(git -C "$SOURCE_DIR" rev-parse HEAD)" \
  --arg app_id "$APP_ID" \
  --arg worker_id "$WORKER_ID" \
  --arg app_archive_sha256 "$APP_ARCHIVE_SHA" \
  --arg worker_archive_sha256 "$WORKER_ARCHIVE_SHA" \
  '{schema_version:1, version:$version, revision:$revision, proxy_preflight_count:1,
    images:{app:{tag:("gallery-app:"+$version), image_id:$app_id, archive:"app.oci.tar", archive_sha256:$app_archive_sha256},
            worker:{tag:("gallery-worker:"+$version), image_id:$worker_id, archive:"worker.oci.tar", archive_sha256:$worker_archive_sha256}},
    publication:{pushed:false, signed:false}}' > "$BUILD_DIR/release-manifest.json"

# PROXY_PREFLIGHT_MARKER: Keep exactly one command probe above; this second marker is documentary.
echo "candidate images and evidence written to $BUILD_DIR"
