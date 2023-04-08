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

## Train Techniques
- Peft, Lora ([link](https://www.youtube.com/watch?v=YVU5wAA6Txo))

## Framework to serve
