# Credits and distribution scope

[Follow OVERLKD Studio on Steam](https://store.steampowered.com/publisher/overlkd)

OVERLKD Studio develops HOT ROD. The HOT ROD engine in [`engine/`](engine/) is a fork of [PreonStar](https://github.com/Trecto34/PreonStar) by Trecto (revision `7ef48fb`), which started as a fork of [q36 (QuarkStar)](https://github.com/Ninnix/q36) by Ninnix; both build on DwarfStar, llama.cpp and GGML. Qwen publishes the [Qwen4 base model family](https://huggingface.co/Qwen/Qwen4-35B-A3B). [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) publish related GGUF conversions. [Khronos](https://registry.khronos.org/vulkan/) maintains Vulkan, and [CachyOS contributors](https://cachyos.org/about/) maintain the operating system used in Studio tests. SuffixDecoding by Gabriele Oliaro, Zhihao Jia, Daniel Campos, and Aurick Qiao informed experiments with lookup-based decoding. [Paper](https://arxiv.org/abs/2411.04975)

## Engine components and licenses

| Component | Path | License | Notice |
| --- | --- | --- | --- |
| PreonStar (Nicolo' D'Evangelista, the ds4.c authors, the ggml authors) | `engine/` (first engine commit, unchanged) | MIT | [`engine/LICENSE`](engine/LICENSE) |
| HOT ROD changes by OVERLKD Studio | `engine/` (later engine commits) | MIT | [`engine/LICENSE`](engine/LICENSE) |
| linenoise (Salvatore Sanfilippo, Pieter Noordhuis) | `engine/linenoise.c`, `engine/linenoise.h` | BSD-2-Clause | header of each file |
| rax (Salvatore Sanfilippo) | `engine/rax.c`, `engine/rax.h`, `engine/rax_malloc.h` | BSD-3-Clause | header of each file |
| iris image decoders (Salvatore Sanfilippo) | `engine/third_party/iris/` | MIT | [`LICENSE`](engine/third_party/iris/LICENSE) |
| Evaluation cases from MMLU-Pro, OlympiadBench, LiveBench (Apache-2.0), NIST Juliet (CC0-1.0), MMLU-ProX (MIT) | `engine/p36_eval_cases.c` (upstream, unchanged) | as listed | [`engine/EVAL_DATA.md`](engine/EVAL_DATA.md) |
| Vulkan headers v1.4.363 (The Khronos Group) | `engine/third_party/vulkan-headers/` | Apache-2.0 OR MIT | [`LICENSE.md`](engine/third_party/vulkan-headers/LICENSE.md), [`LICENSES/`](engine/third_party/vulkan-headers/LICENSES/) |

Build tools that are not part of this repository: a C compiler, GNU make, glslang and shaderc. The model weights are not in this repository; [HOTROD-CODER v2 (BCQ)](https://huggingface.co/overlkd/HOTROD-CODER-v2-BCQ) and [v1](https://huggingface.co/overlkd/HOTROD-CODER-v1-BCQ) on Hugging Face carry their own license (Apache-2.0, from Qwen4-35B-A3B) and notices.

## Kits

The Benchmark Kit and TraceCheck include original Python tools. [Benchmark Kit license](benchmark-kit/LICENSE) · [TraceCheck license](tracecheck/LICENSE). Apache-2.0 applies to the Python files in these two kits. OVERLKD Studio retains its rights in the project marks, banner, documentation and benchmark data. Steam links lead to official storefronts. Upstream files are subject to their own terms.

## v1.3.0

The HOT ROD launcher and portable client are distributed under the MIT terms in [engine/LICENSE](engine/LICENSE), copyright 2026 OVERLKD Studio. Node.js, Pi and the optional projector are installed separately. [HOTROD-CODER v2 Large](https://huggingface.co/overlkd/HOTROD-CODER-v2-Large-BCQ) is a separate Apache-2.0 model distribution with its own license and notice.
