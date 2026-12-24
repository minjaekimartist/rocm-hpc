# 언어 모델

언어 모델은 글이 어떻게 이어질지 예측하는 신경망입니다. 저장소에는 완전한 언어 모델 프로그램이 두 개 있습니다. 앞
장에서 본 것에 *어텐션*만 더하면 됩니다.

## 직접 학습시키기

[`transformer`](https://github.com/minjaekimartist/rocm-hpc/blob/master/examples/transformer.rs)는 이 라이브러리의
소스 코드로 작은 모델을 학습시킨 다음, 그 뒤를 이어 쓰게 합니다.

```bash
cargo run --release --features rocblas,miopen --example transformer
```

MI100에서 8초쯤 걸립니다. 결과는 Rust처럼 보이지만 컴파일되지는 않습니다. 이 모델은 글자밖에 모르고 읽은 글도 아주
적습니다. 큰 모델도 원리는 같고, 모든 것이 훨씬 많을 뿐입니다.

## 공개된 모델 쓰기

[`llama`](https://github.com/minjaekimartist/rocm-hpc/blob/master/examples/llama.rs)는 Llama, Qwen2, Qwen3 계열의
모델을 실행합니다. 270MB짜리 작은 모델을 내려받아 보세요.

```bash
mkdir -p models/SmolLM2-135M && (cd models/SmolLM2-135M && curl -fL --remote-name-all https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/{config.json,tokenizer.json,model.safetensors})
```

```bash
cargo run --release --features rocblas,miopen --example llama -- models/SmolLM2-135M "Water boils at"
```

모델과 대화하는 방법은 소스 파일의 맨 위에 적혀 있습니다. 이 작은 모델은 주로 영어를 배웠으므로, 한국어로 쓰려면
Qwen 계열이 더 낫습니다.

## 속에 담긴 생각

**토큰.** 글을 조각으로 나누고 조각마다 번호를 붙입니다. *임베딩*은 이 번호를 뜻을 나타내는 숫자 목록으로 바꿉니다.

**어텐션.** 토큰마다 앞에 나온 토큰 중 무엇이 중요한지 정합니다. "고양이가 우유를 다 마시고 그릇을 핥았다"에서
*핥았다*를 이해하려면 *고양이*를 돌아보아야 합니다. 토큰은 저마다 질문(*query*)을 하나 던지고, 이름표(*key*)와
내용(*value*)을 내놓습니다. 질문과 이름표가 맞으면 그 내용이 전해집니다. 라이브러리의 `nn::Attention`이 이 일을
합니다.

**캐시.** 단어 하나를 쓰려면 앞에 나온 모든 단어의 key와 value가 필요합니다. 이 값은 바뀌지 않으므로 `nn::KvCache`가
보관해 둡니다. 캐시가 없다면 단어를 쓸 때마다 글 전체를 다시 계산해야 합니다.

**여러 글을 한꺼번에.** 글 하나를 쓰는 데는 GPU의 작은 일부만 쓰입니다. `transformer` 예제에서 글 하나를 쓰면 1초에
2,000글자쯤 나오지만, 32개를 한꺼번에 쓰면 모두 합쳐 57,000글자쯤 나옵니다.

## 직접 해 보기

- `transformer`가 다른 글을 배우게 해 보세요. 파일의 어느 부분을 바꿔야 할까요?
- `llama`에서 `Config::read`를 읽어 보세요. 모델은 자신에 대해 무엇을 알려 주어야 할까요?
