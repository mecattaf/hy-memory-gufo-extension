# Community release

A release is proposed only after the actual source revision, installed module,
independent model checks and supported serving paths pass the gates in
[QUALIFICATION.md](QUALIFICATION.md). Publish measured limitations with the
results. Higher precision is not evidence of higher task accuracy by itself.

## Source and artifacts

1. Record the pinned Gufo/SDK revision, toolchain, model revision, dependency
   locks, exact tested source and binary hashes. Keep original failed runs
   distinguishable from the final results.
2. Check new and changed C++ with the repository's `.clang-format`; validate
   `extension.json` and the model lock with Gufo's metadata and model-lock
   tools. Confirm that every included Gufo header is public, and that any
   experimental header is listed in the README's Gufo compatibility section.
   Confirm that every linked library is declared; SDK-found CMake targets that
   the manifest cannot declare belong in the README's Build requirements.
3. Test the final public source through `gufo extension install <source>@<commit>`
   against the documented Gufo version, in a fresh extension directory. Run
   the explicit Cargo fetch step first, then install with networking
   unavailable; a fresh empty `CARGO_HOME` must instead stop at configure with
   the fetch message. Verify provider discovery, source/model licenses and
   applicable runtime data in the installed artifact. Do not equate an in-tree
   development build with this installation check.
4. Check the source tree for weights, compiled artifacts, generated binary
   blobs, credentials, private paths and unrelated files. Runtime inference
   must have no network calls or child processes. Source dependencies must be
   pinned and reviewable; no opaque build-time downloads.
5. Publish the exact source revision and release notes under the maintainer's
   account. Release notes identify precision, model/reference revisions,
   correctness and semantic-quality scope, speed settings, and remaining gaps.

For this repository, GitHub writes use the authenticated `gh` CLI as
`mecattaf`. Before every write, run `gh api user --jq .login` and require that
exact login; verify the resulting author after writing. A connected app or
another account is not a fallback.

## Registry submission

Follow the [registry's current instructions](https://github.com/gufo-org/gufo-extension/blob/main/README.md)
and [review policy](https://github.com/gufo-org/gufo-extension/blob/main/REVIEW.md).
The registry lists reviewed immutable source revisions; it does not certify
model accuracy or performance.

From a fresh clean checkout of the exact public commit, compute its digest
with the registry's `tools/registry.py digest`. Add one
`extensions/hymemory.json` entry with:

- name `hymemory`, the public repository URL, license expression `Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND MIT AND
  Unicode-3.0` (including adapted PyTorch and static Rust/native dependencies), and
  reachable consenting maintainer `@mecattaf`;
- version equal to `extension.json`, the full commit hash, exact tree digest,
  the `api_version` of `extension.json` (now `>= 0.3.111`, no upper bound), and only the tested `linux` platform;
- concise release notes grounded in the final retained evidence.

Run `tools/registry.py index`, `tools/registry.py check`, and
`tools/registry.py verify hymemory`. Open one extension PR and complete the
registry template: exact release, license, model-weight source/license,
maintainer, tested install path/Gufo revision, evidence, and generated index.
The maintainer's source review and approval is a separate step. A registry PR
is a submission, not an accepted or published registry entry.

Never edit a merged release in place. A fix gets a new source commit/version
and a new reviewed release. Recompute the digest after the final source
change; local untracked files alter the tree digest too.
