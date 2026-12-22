---
title: deltapack chat
emoji: 📦
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: A base model and its fine-tunes as small deltas, side by side
tags:
  - deltapack
---

# deltapack chat

One 4-bit base model in memory, and each fine-tune as a small delta on top of it:
pick a model, turn its strength up or down, or compare two answers side by side.
Made with [deltapack](https://github.com/elgntl/deltapack); it runs on CPU, so
answers take a few seconds.

Run the same on your computer:

```bash
pip install "deltapack[torch]"
deltapack serve MODELS
```
