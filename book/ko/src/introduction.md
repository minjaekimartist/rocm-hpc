# 들어가며

[Read in English](../en/index.html)

요즘 GPU는 1초에 수조 번을 계산합니다. 이 책은 Rust와
[`rocm-hpc`](https://crates.io/crates/rocm-hpc) 크레이트를 사용해 AMD GPU로 시뮬레이션, 선형대수,
머신러닝을 하는 방법을 설명합니다.

Rust를 조금 아는 분을 위한 책입니다. GPU는 전혀 몰라도 괜찮습니다. 수학이 나오는 장에서는 그 결과가
무엇을 뜻하는지 쉬운 말로 풀어 씁니다.

## 준비물

- [ROCm](https://rocm.docs.amd.com) 7.1이 설치된 Linux. ROCm은 GPU 계산을 위한 AMD의 소프트웨어입니다.
- ROCm이 지원하는 AMD GPU
- Rust 1.88 이상

> 이 라이브러리와 책에 나오는 모든 프로그램은 지금까지 Instinct MI100에서만 실행해 보았습니다. 책에
> 나오는 시간과 속도도 모두 이 카드에서 잰 값입니다. 다른 GPU에서는 속도는 달라도 결과는 같아야 합니다.
> 그렇지 않다면 [이슈를 남겨 주세요](https://github.com/minjaekimartist/rocm-hpc/issues).

## 읽는 방법

기초에 해당하는 네 장은 순서대로 읽는 것이 좋습니다. 그다음부터는 장마다 내용이 거의 독립적이므로 관심
있는 곳부터 읽어도 됩니다.

책에 나오는 프로그램은 모두 그대로 실행되는 완전한 프로그램이며, 저장소에 들어 있습니다. 다음과 같이
내려받으세요.

```bash
git clone https://github.com/minjaekimartist/rocm-hpc
cd rocm-hpc
```

각 장에 적힌 이름으로 실행할 수 있습니다.

```bash
cargo run --release -p rocm-hpc-book --bin first
```

프로그램은 영어판과 함께 쓰기 때문에 주석이 영어로 되어 있습니다. 중요한 내용은 본문에서 모두 설명합니다.

이 책은 개념을 설명하는 책이라서 모든 함수를 다루지는 않습니다. 전체 목록은
[API 문서](https://docs.rs/rocm-hpc)(영어)에 있습니다.
