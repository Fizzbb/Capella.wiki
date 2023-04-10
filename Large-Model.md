## Open source large model
- Stable Diffusion
- LLaMA (7B - 65B)
## Framework to train (3D parallelism, tensor, pipeline, data)
### Pytorch
- Megatron-LM (Nvidia, model parallelism framework for transformer based large model)
- DeepSpeed (Microsoft, model parallelism framework)
- PyTorch [FSDP](https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-api/) (data parallel, but model and optimizer are sharded among workers)
- [Accelerate](https://huggingface.co/docs/accelerate/index), Built on torch_xla and torch.distributed, 🤗 Accelerate takes care of the heavy lifting, so you don’t have to write any custom code to adapt to these platforms. Convert existing codebases to utilize [DeepSpeed](https://huggingface.co/docs/accelerate/usage_guides/deepspeed), perform [fully sharded data parallelism](https://huggingface.co/docs/accelerate/usage_guides/fsdp), and have automatic support for mixed-precision training!

### JAX
- @jax.pjit
- @jax.pmap
- [Alpa](https://ai.googleblog.com/2022/05/alpa-automated-model-parallel-deep.html), auto model parallel for deep learning

## Fine-tune Techniques
- Peft, Lora ([link](https://www.youtube.com/watch?v=YVU5wAA6Txo))

## Framework/SDK to serve
- TensorRT, optimize inference using techniques such as quantization, layer and tensor fusion, kernel tuning, and others on NVIDIA GPUs