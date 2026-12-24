# Language models

A language model is a neural network that predicts how a text goes on. The repository has two
complete programs for it, which use only what the last chapters showed, plus *attention*.

## Train your own

[`transformer`](https://github.com/minjaekimartist/rocm-hpc/blob/master/examples/transformer.rs)
trains a small one on the source code of the library, and then writes more of it:

```bash
cargo run --release --features rocblas,miopen --example transformer
```

That takes about 8 seconds on an MI100. The result looks like Rust, but does not compile. The model
only knows letters, and has read very little. The large models work in the same way, with more of
everything.

## Use a published one

[`llama`](https://github.com/minjaekimartist/rocm-hpc/blob/master/examples/llama.rs) runs models of the
Llama, Qwen2 and Qwen3 families. Download a small one, of 270 MB:

```bash
mkdir -p models/SmolLM2-135M && (cd models/SmolLM2-135M && curl -fL --remote-name-all https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/{config.json,tokenizer.json,model.safetensors})
```

```bash
cargo run --release --features rocblas,miopen --example llama -- models/SmolLM2-135M "Water boils at"
```

The top of the file explains how to chat with a model.

## The ideas inside

**Tokens.** Text is cut into pieces, and each gets a number. An *embedding* turns it into a list of
numbers that stands for its meaning.

**Attention.** For each token, the model decides which earlier ones matter. In "the cat drank its
milk", *its* has to look at *cat*. Every token asks a question (*query*), and every token offers a
label (*key*) and content (*value*). Where the question fits a label, the content flows. In the
library, this is `nn::Attention`.

**The cache.** To write a word, the model needs the keys and values of all words before. They do not
change, so `nn::KvCache` keeps them. Without it, each new word would mean to compute the whole text
again.

**Several texts at once.** Writing one text uses only a small part of the GPU. In the `transformer`
example, one text gets about 2,000 characters a second, and 32 at once get about 57,000 in total.

## Try it

- Let `transformer` learn from another text. Which part of the file has to change?
- Read `Config::read` in `llama`. What does a model have to tell about itself?
