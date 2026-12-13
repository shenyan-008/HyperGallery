#!/usr/bin/env bash
# PURPOSE: Fetch one checksummed artifact through independent resumable curl processes.
# WHEN: A Docker build must retain a partial artifact across failed attempts and builds.
# MAINTAIN: Keep the four positional arguments and five-attempt safety bound stable.
# DO NOT: Use curl retry flags, delete partial files, or publish an unchecked artifact.
set -u

if [ "$#" -ne 4 ]; then
    echo "usage: $0 <url> <sha256> <partial-path> <output-path>" >&2
    exit 2
fi

url="$1"
expected_sha256="$2"
partial="$3"
output="$4"

mkdir -p "$(dirname "$partial")" "$(dirname "$output")"

attempt=1
downloaded=0
while [ "$attempt" -le 5 ]; do
    if curl --fail --location --continue-at - --connect-timeout 30 --max-time 900 \
        --output "$partial" "$url"; then
        downloaded=1
        break
    fi
    attempt=$((attempt + 1))
done

if [ "$downloaded" -ne 1 ]; then
    echo "artifact download failed after 5 independent curl attempts" >&2
    exit 1
fi

if [ ! -f "$partial" ]; then
    echo "curl reported success without creating the partial artifact" >&2
    exit 1
fi

actual_sha256=$(sha256sum "$partial" | awk '{print $1}')
if [ "$actual_sha256" != "$expected_sha256" ]; then
    echo "artifact checksum verification failed" >&2
    exit 1
fi

if [ -e "$output" ]; then
    existing_sha256=$(sha256sum "$output" | awk '{print $1}')
    if [ "$existing_sha256" = "$expected_sha256" ]; then
        exit 0
    fi
    echo "refusing to replace an existing output artifact" >&2
    exit 1
fi

cp "$partial" "$output"
