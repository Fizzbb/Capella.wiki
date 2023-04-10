## Open source large model
- Stable Diffusion
- LLaMA (7B - 65B)
## Framework to train (3D parallelism, tensor, pipeline, data)
### Pytorch
- Megatron-LM (Nvidia, model parallelism framework for transformer based large model)
- DeepSpeed (Microsoft, model parallelism framework)
- PyTorch [FSDP](https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-api/) (data parallel, but model and optimizer are sharded among workers)
### JAX
- @jax.pjit
- @jax.pmap
- [Alpa](https://ai.googleblog.com/2022/05/alpa-automated-model-parallel-deep.html), auto model parallel for deep learning

## Fine-tune Techniques
- Peft, Lora ([link](https://www.youtube.com/watch?v=YVU5wAA6Txo))

## Framework/SDK to serve
- TensorRT, optimize inference using techniques such as quantization, layer and tensor fusion, kernel tuning, and others on NVIDIA GPUs