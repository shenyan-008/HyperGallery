<!-- PURPOSE: Explain the empty Gallery model-pack template for offline operators. WHEN: Preparing a signed local model pack. MAINTAIN: Keep licensing and verification claims conservative. DO NOT: Claim this repository contains model weights or redistribution permission. -->
# Gallery Model Pack Template

This directory contains no model weights, private signing keys, or completed license audit evidence.

Build a pack only from explicit local files whose manifest entry passes `services.model_manifest.validate_manifest_entry`. A public or offline pack contains only models marked both `redistributable: true` and `status: verified`. The pack manifest is Ed25519-signed and must be verified before import.

`buffalo_l` is deliberately excluded from pack artifacts. Operators may import it separately only when they hold the required InsightFace rights; its research-only restriction is not changed by this template.

For RAM++, put the upstream NOTICE at the declared contained path and bind its SHA256 in the entry. For derived Places365 ONNX, record the source PT SHA256 plus export tool and version. Do not replace placeholders in the template with guessed values.

Use `python scripts/verify_model_pack.py --pack <local-pack-directory> --public-key <local-public-key-file>` before local import. The verifier neither connects to a network nor downloads anything.
