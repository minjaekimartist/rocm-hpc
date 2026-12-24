# 첫 번째 프로그램

프로젝트를 만들고 크레이트를 추가합니다.

```bash
cargo new hello-gpu
cd hello-gpu
cargo add rocm-hpc
```

crates.io에서의 이름은 `rocm-hpc`이지만 코드에서는 `hpc`라고 씁니다. ROCm이 `/opt/rocm`에 없다면 환경
변수 `ROCM_PATH`에 그 경로를 지정하세요.

`src/main.rs`에 다음 코드를 넣고 `cargo run`으로 실행합니다.

```rust
{{#include ../../src/bin/first.rs:all}}
```

저희 카드에서는 이렇게 출력됩니다.

```text
DeviceInfo { name: "AMD Instinct MI100", arch: "gfx908:sramecc+:xnack-", total_memory: 34342961152, integrated: false }
[1.0, 2.0, 3.0]
```

## 무슨 일이 일어났을까요?

```rust
{{#include ../../src/bin/first.rs:device}}
```

`Device`는 GPU 하나를 나타냅니다. CPU에 작은 GPU가 내장된 경우가 많은데, `first_discrete`는 그런 것을
건너뜁니다.

`Stream`은 GPU가 할 일을 줄 세워 두는 대기열입니다. 이 책에서 하는 거의 모든 일이 스트림을 거칩니다.

```rust
{{#include ../../src/bin/first.rs:copy}}
```

`Buffer`는 GPU에 있는 메모리입니다. GPU는 자기만의 메모리를 따로 가지고 있어서 **프로그램이 그 안을 직접
들여다볼 수 없습니다**. 그래서 데이터는 늘 세 단계를 거칩니다. 앞으로 모든 장에서 보게 될 흐름입니다.

1. `from_slice`가 데이터를 프로그램에서 GPU로 복사합니다.
2. GPU가 그 데이터로 일을 합니다. 여기서는 다른 버퍼로 복사만 합니다.
3. `read`가 결과를 다시 가져옵니다.

`Vec`과 마찬가지로, `Buffer`가 스코프를 벗어나면 GPU 메모리도 해제됩니다.

GPU 메모리가 부족할 때처럼 어느 단계든 실패할 수 있습니다. 그래서 줄마다 `?`가 붙어 있고 `main`은
`hpc::Result`를 반환합니다.

## 기능(feature)

라이브러리의 나머지는 여러 부분으로 나뉘어 있어서 필요한 것만 켜서 씁니다.

```bash
cargo add rocm-hpc --features rocsolver,hipfft
```

| 기능 | 모듈 | 용도 |
|---|---|---|
| `rocblas` | `hpc::blas` | 행렬과 벡터의 곱셈 |
| `rocsolver` | `hpc::solver` | 연립방정식과 고윳값. `rocblas`를 포함합니다 |
| `hipsparse` | `hpc::sparse` | 대부분이 0인 행렬 |
| `hipfft` | `hpc::fft` | 푸리에 변환 |
| `hiprand` | `hpc::random` | 난수 |
| `miopen` | `hpc::nn` | 신경망 |

## 직접 해 보기

- `Device::all()`로 컴퓨터에 있는 모든 GPU를 출력해 보세요.
- GPU 메모리보다 큰 버퍼를 만들고 어떤 오류가 나는지 살펴보세요.
