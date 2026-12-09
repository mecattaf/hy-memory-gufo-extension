# Source provenance

Gufo 0.39.0, commit `ca42c1761cc900cd823961e58d9c02ee9bf86133`, supplies
the public extension API, scheduler, sampler, state and cache implementations.
This extension includes Gufo only through `<gufo/ext/...>` headers and declares
the required API revision in `extension.json`. Headers outside Gufo's source
promise are listed in the README's Gufo compatibility section.

The Apache-2.0 safetensors loader, CPU tokenizer/Jinja bridge, component cache
adapter and runner scaffolding are adapted and modified from
`mecattaf/granite-gufo-extension`, development commit
`f78da22b0fff8bdf3dcb92c9947a68c7f03c8ec9`. HYV3 changes remove image and MTP
state, load untied text embeddings/head and individual MoE experts, and implement
the checkpoint's attention, routing and memory-writer prompt contracts.

RMS reduction geometry includes code adapted from PyTorch's BSD-3-Clause
normalization implementation. Its notice and license are retained in
`third_party/pytorch-LICENSE` and the affected source comments.

The Hy4 extension by `franzmoca` was studied as an engineering reference.
Hy4's different MLA, hyperconnections, Engram and DFly2 model code is not
included in this provider.

The numerical reference uses the pinned Hugging Face HYV3 implementation,
with checkpoint-loading compatibility adaptations explicitly recorded by its
capture tool. Tencent's original model files are immutable inputs, not copied
into this source repository.
