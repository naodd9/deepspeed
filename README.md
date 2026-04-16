# PyTorch vs DeepSpeed

A concise comparison of **PyTorch** and **DeepSpeed** implementations across real-world training examples.

## 📌 What’s Inside

The `ds_code_report.md` file compares:

- Training flow  
- Performance optimizations  
- Memory usage  
- Distributed strategies  

Across examples like:
- CIFAR, ImageNet  
- Pipeline & tensor parallelism  
- Offloading (CPU/NVMe)  
- BERT (GLUE, SQuAD)  
- Stable Diffusion, GANs  
- Megatron & DeepSpeed features  

## ⚡ Purpose

Understand how **DeepSpeed extends PyTorch** to:
- Scale training efficiently  
- Reduce memory usage  
- Enable large model training  

## 📚 Source Code

All examples are based on official implementations from:

- PyTorch: https://github.com/pytorch/pytorch  
- DeepSpeed: https://github.com/microsoft/DeepSpeed  

## 🎯 Takeaway

> DeepSpeed builds on PyTorch to make large-scale training faster and more efficient.
