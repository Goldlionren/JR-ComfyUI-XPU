# Public release audit

## V1.1.0 publication review

The public V1.1.0 commit descends directly from the audited V1.0.1 public release. Its three YuE2 computation modules are byte-identical to production commit `495e04f569e31c456ca97e84aa700a0caa53000a`. Public integration uses configurable device and asset paths, an operator-supplied workflow and local certification inputs. The GitHub release uses the source archives of the public tag.

The allowlist covers runtime and reference code, CPU tests, packaging, documentation and aggregate measurements. The review checks refs and Git ancestry, tracked and nonignored files, credential patterns, known private workflow text, binary payloads, prohibited assets and third-party notices. The public verifier's audio and dispatch checks were exercised locally with synthetic history, recorded phase counters and a previously generated FLAC. [Third-party notices](../THIRD_PARTY_NOTICES.md) · [Benchmark conditions](YUE2_PERFORMANCE.md)

## V1.0.1 publication record

Production commit `8cbcbcc6058cc77e78be72c72d275d5f69f491bb` and the independent public root commit share the release name `jr-comfyui-xpu-b60-int8-v1.0.1`. Resolve the public identifier with `git rev-parse 'jr-comfyui-xpu-b60-int8-v1.0.1^{commit}'`. The production repository remains local.

The local publication review enumerated all refs and reflogs, 42 commits, 1,446 historical blob versions and 1,221 unique paths. It inspected tracked and non-ignored untracked files, file types, file sizes, historical content, credential-pattern matches and upstream notices. Personal workflow and prompt records and operational evidence appeared in the tracked history. A fresh allowlisted export excludes that history, identity material, user assets, internal logs, model binaries and generated outputs.

The custom_nodes directory contains the model dispatch, memory hook and Krea conditioning integration. Public packaging replaces host-specific device reporting with the selected PCI address, exposes operator-supplied workflow paths, and starts the pinned DynamicVRAM profile. The scripts under reference/ are engineering source for the managed installation. Private fixtures, registry state, native binaries, generated node bundles and user data must be provided by the operator to reproduce site-level certification. Test outcomes attributed to the production system apply to the production commit. The portable Compose example was verified through configuration and packaging checks.
