# SwiftFL 혼잡 인지 트래픽 스케줄링 설계

SwiftFL은 현재 모델로 학습한 결과(normal)와 예측 모델로 미리 학습한 결과(speculative)를 함께 사용한다. 두 종류가 하나의 업링크를 공유할 때 normal 결과를 먼저 보내면 서버의 대기시간도 줄어드는지 조사한다. **개별 업데이트가 도착하는 시각**과 **필수 업데이트가 모두 모이는 시각**을 구분하는 것이 핵심이다.

## 50라운드 실험 결과 열기

이 PC의 Anaconda Prompt에서 실행하면 저장된 결과를 읽어 기본 브라우저에서 연다. 인터넷 연결은 필요 없다.

```bat
conda activate gFL
cd /d C:\Users\WMNL-LAB-PC_MS\Desktop\swiftfl_ae
python scripts\plot_traffic_results.py --stage study
```

첫 화면에서 시드 12345의 9라운드를 본다. FIFO에서는 normal 10명이 98.26초, speculative 3명이 93.74초에 모인다. Adaptive에서는 각각 78.77초와 98.26초다. 두 방식 모두 긴 막대가 끝나는 98.26초에 집계한다. **라운드 시작부터** 잰 값이므로 개별 업데이트의 평균 업로드 지연과 다르다. 8라운드로 이동하면 warm-up 동안에는 normal 결과만 필요하다는 점도 확인할 수 있다.

반대 사례는 시드 12346의 11라운드다. 여기서는 normal 정원이 FIFO 78.78초, Adaptive 80.34초로 Adaptive에서 오히려 1.56초 늦게 찼다. 두 방식의 집계까지 걸린 시간은 99.92초로 같다. 한 라운드의 사례와 전체 평균을 구분해서 읽는다.

아래 명령은 같은 화면 하단의 그림을 각각 연다. 창을 띄우지 않고 파일만 만들려면 `--no-show`를 붙인다.

```bat
python scripts\plot_traffic_results.py --stage study --view summary
python scripts\plot_traffic_results.py --stage study --view timing
python scripts\plot_traffic_results.py --stage study --view feedback
```

| 그림 | 확인할 내용 |
| --- | --- |
| summary | 위쪽은 두 종류가 필요한 9~50라운드의 지연이다. 아래 표는 1~50라운드의 전체 결과다. FedAvg는 speculative를 쓰지 않아 아래 표에만 있다. |
| timing | 위쪽은 9라운드에 필요한 각 집단의 마지막 수신 시각과 실제 집계 시각이다. 아래는 시드별 큐 p95와 첫 시드의 검증 정확도다. 같은 값은 선이 겹친다. |
| feedback | 위쪽은 X에서 적응 기준을 바꾼 결과와 고정 비율을 비교한다. 아래쪽은 D에서 공유 링크 용량 감소 전후의 normal 선두 대기시간과 설정 비율 ρ다. |

## 실제 FEMNIST 50라운드 결과

X 환경에서 공유 업링크를 30 Mbps로 두고 다섯 방식에 각각 같은 세 시드를 적용했다. 아래 지연은 9~50라운드만 모은 시드별 지표의 평균이다. 마지막 두 열은 50라운드 전체 결과다. 시간 단위는 시뮬레이션 초다.

| 방식 | normal 큐 평균 | normal 큐 p95 | normal 전송 평균 | speculative 전송 평균 | 최종 집계 시각 | 최종 test 정확도 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO | 13.57 | 28.11 | 25.37 | 36.59 | 5,041.81 | 73.21% |
| Strict | 12.47 | 25.45 | 23.10 | 40.00 | 5,041.81 | 73.21% |
| Fixed 30% | 15.02 | 34.32 | 26.83 | 35.85 | 5,041.81 | 73.21% |
| Adaptive | 12.79 | 26.55 | 23.53 | 40.00 | 5,041.81 | 73.21% |
| FedAvg | 해당 없음 | 해당 없음 | 해당 없음 | 해당 없음 | 4,140.22 | 73.18% |

- **통신 지연**을 보면 Adaptive는 FIFO 대비 normal 큐 p95를 5.6%, normal 업데이트 평균을 7.3% 줄였다. 그동안 speculative 업데이트 평균은 9.3% 늘었다. 이 조건에서 normal 지연이 가장 낮은 방식은 Strict였다. FedAvg는 두 종류가 함께 발생하는 라운드가 없어 위 지연 열에서 제외한다. 전체 50라운드의 FedAvg normal 큐 p95는 25.45초, 전송 평균은 23.28초다.
- **실제 집계**를 보면 세 시드의 공동 집계 126회 중 Adaptive가 FIFO보다 normal 정원을 먼저 채운 경우는 117회다. 나머지 9회에서는 더 늦었다. Adaptive는 126회 모두 speculative가 마지막에 도착했다. FIFO와 비교한 실제 집계 시각 차이는 모든 라운드에서 0초였다. 각 SwiftFL 실행은 42라운드에 걸쳐 speculative 작업 126개를 실행하고 126개를 고유하게 반영했다.
- **정확도**를 보면 SwiftFL의 네 방식 모두 50라운드의 평균 검증 정확도가 67.85%였다. 다섯 방식, 세 시드 모두 70% 검증 목표에 미도달했으므로 TTA 단축 여부는 판단할 수 없다. FedAvg는 같은 라운드 예산을 더 짧은 시간에 마쳤다. 세 시드의 결과만으로 작은 테스트 정확도 차이가 유의미하다고 결론 내리기 어렵다.

같은 시드 안에서 SwiftFL 네 방식의 업로드 626개를 각각 라운드, 종류, 클라이언트 ID로 연결해 보니 전송 준비 시각과 바이트 수가 모두 일치했다. 500개의 normal 결과와 126개의 speculative 결과를 같은 속도의 링크에서 빠짐없이 전송하므로 마지막 전송이 끝나는 시각도 같았다.

### 비율을 자동 조절한 효과는 있었나?

X 주 실험에서 두 큐가 동시에 기다리는 순간 중 ρ가 최솟값 5%에 있었던 비율은 세 시드 평균 98.2%였다. 보조 실험은 **시드 12345 하나**로 수행했다.

| X, 30 Mbps | normal 큐 p95 (초) | normal 전송 평균 (초) | speculative 전송 평균 (초) |
| --- | ---: | ---: | ---: |
| 고정 30% | 34.13 | 27.36 | 34.92 |
| 고정 5% | 26.06 | 23.87 | 39.42 |
| Adaptive (0.1초, 0.3초) | 26.06 | 23.87 | 39.42 |
| Adaptive (1초, 3초) | 26.06 | 23.87 | 39.41 |
| Adaptive (3초, 10초) | 26.06 | 23.89 | 39.40 |
| Adaptive (5초, 15초) | 26.82 | 24.29 | 39.38 |

이 시드에서 기본 Adaptive와 고정 5%의 업데이트 수신 시각은 626건 모두 일치했다. FIFO보다 normal이 빨라진 이유를 피드백 자체의 이점으로 설명하기에는 근거가 부족하다. 고정 5%로도 같은 전송 완료 시간을 얻었기 때문이다. 기준을 가장 높인 경우에는 normal p95가 늘어났다.

D에서는 484.21~554.21초 동안 회선을 100 Mbps에서 약 33.33 Mbps로 낮췄다. normal 선두 대기시간은 이 구간에서 최대 10.10초였고 ρ는 486.4초에 5%로 내려갔다. 회선 용량이 복구돼도 빈 큐는 낮은 지연으로 세지 않아 ρ는 바로 올라가지 않았다. 복구 후 120초 동안 두 차례 10%로 올랐다가 각각 5%로 돌아갔다. D는 제어기의 반응을 본 단일 실행이므로 다른 방식 대비 개선을 판단할 수 없다.

## 기존 실행 경로와 집계

공식 `scripts/example/swiftfl_convnet2_on_femnist.yaml`은 단일 프로세스 standalone에서 `SpecStandaloneRunner`를 선택한다. worker registry는 `IdpSpec`을 `SpecClient`와 `idpSpecServer`에 연결한다. normal 모델은 core Client의 `callback_funcs_for_model_para`, speculative 모델은 SpecClient의 `callback_funcs_for_spec_model_para`에서 로컬 학습을 시작한다. 두 경로는 받은 모델 메시지와 같은 종류의 이름으로 서버에 업데이트를 돌려준다. normal은 `baseServer.callback_funcs_model_para`에서 타임스탬프를 갱신한 뒤 core Server 핸들러로 넘어가고, speculative는 `idpSpecServer.callback_funcs_spec_model_para`가 현재 버전과 일치하는 결과를 버퍼에 넣는다.

기존 standalone 루프는 공용 deque에서 클라이언트 방향 메시지를 직접 전달하고 서버 방향 메시지를 timestamp 순으로 꺼낸다. 확장 옵션이 켜지면 이 루프에 도착 이벤트를 연결한다. 전송 시점에 payload를 복제하고, 송수신 방향과 메시지 종류로 학습 트래픽을 식별한다. 모델 다운로드가 끝난 클라이언트만 기존 핸들러를 실행하고, 업로드 전체가 수신될 때 서버 핸들러를 한 번 실행한다. Predictor, Compensator, Coordinator, 모델 버전 검사와 샘플러를 그대로 사용한다.

`check_and_move_on()`은 일반 라운드에서 normal 정원 전체를, speculative 집계 라운드(`state > start_spec_round + 1` 및 예측 주기 일치)에서 normal과 speculative 정원을 모두 확인한다. 공식 warm-up 설정의 `start_spec_round`는 6이고 첫 speculative 집계 후보는 0 기반 라운드 8이다. `optimal_all`의 공식 `spec.sample_client_rate=0.1`은 100명 중 10명이다. 실험에서는 공식 `spec.sample_client_num=3`을 지정한다. 대역폭 비율 ρ와 참여자 수는 독립적이다.

## 링크와 시간 모델

클라이언트별 access uplink에서 직렬화가 끝난 chunk가 공용 게이트웨이에 들어간다. 공용 업링크는 10/30/100 Mbps이며 한 번에 chunk 하나를 직렬화한다. 기본 chunk는 16 KiB이며 마지막 chunk는 실제 바이트를 사용한다. 송신별 payload ID, 클라이언트 ID, 버전, chunk 번호와 크기를 추적한다. 모델 다운로드는 수신자별 unicast로 별도의 50 Mbps FIFO 링크에 넣는다. 제어 메시지는 지연 없이 전달한다. 전파 지연과 헤더 비용은 0이며 바이트는 직렬화된 payload 크기로 정의한다.

H의 access는 모두 100 Mbps, X는 별도 seed 난수로 선택한 20%의 access가 5 Mbps다. D는 H에 더해 지정된 시뮬레이션 구간 동안 공용 uplink가 1/3 속도로 작동한다. 진행 중 chunk는 구간별 속도로 남은 비트만 전송한다.

FIFO는 공용 큐 도착 순, strict는 chunk 경계에서 normal 우선이다. Fixed와 adaptive는 두 큐에 backlog가 함께 있을 때 실제 서비스 바이트와 ρ로 가중 서비스 편차를 갱신한다. 단일 큐는 전체 링크를 쓰며 경쟁 구간의 편차는 초기화한다. Adaptive는 100 ms마다 전송 중인 chunk를 제외한 normal 선두 대기시간을 본다. 300 ms 초과 시 ρ를 절반으로 내리고 카운터를 0으로 만든다. 100 ms 미만 두 번 연속이면 0.05를 더하고 카운터를 0으로 만든다. 빈 큐와 중간 범위(경계 포함)도 카운터를 0으로 만든다. ρ는 [0.05, 0.80] 범위이며 초기값은 0.30이다.

클라이언트 연산 준비 시각은 공식 장치 기반 계산 비용과 클라이언트의 직렬 실행 제약으로 정한다. 기존 통신 추정값은 제외한다. 서버 Predictor 학습·동기화·예측, 보정, 집계와 평가의 실제 연산은 수행하되 시뮬레이션에서는 비용 0으로 두는 네트워크 중심 모델을 사용한다. 이 연산을 포함한 runner 실제 경과시간은 별도로 기록한다.

## 측정과 해석

normal chunk의 게이트웨이 대기 평균과 p95, 종류별 준비→서버 전체 수신 지연, 실제 바이트, ρ 시계열, 라운드별 두 정원 충족과 집계 시각을 저장한다. speculative 다운로드가 클라이언트 학습을 실행한 횟수와 모델 반영 경로가 완료된 고유 (버전, 클라이언트) 집합을 따로 센다. 동일 seed별 분할과 장치 정보로 각 방식을 새로 학습한다. FEMNIST의 검증 분할을 확보하고 서버에서 집계하며 최초 validation 목표 도달 시각과 예산 마지막 평가의 test accuracy를 기록한다.

normal 지연 개선만으로는 집계 시각이 앞당겨지지 않는다. 두 정원이 필요한 라운드는 느린 정원이 병목이다. 슬라이드 5에서 10 Mbps로 각 1,000,000 bytes를 전송하면 normal 완료는 FIFO 1.60초, strict 0.80초지만 두 정원 완료와 집계 가능 시각은 모두 1.60초다. 모든 전송이 필수이고 게이트웨이에 도착하는 바이트와 시각이 정책 간에 같다면, 큐가 찬 동안 쉬지 않는 링크에서 순서를 바꿔도 남은 전체 전송량은 같다. 집계가 앞당겨지려면 스케줄링이 이후 작업의 준비 시각을 앞당기거나, 필수 결과와 경쟁하는 다른 트래픽이 있어 마지막 필수 결과가 더 일찍 도착해야 한다. 검증 목표 도달 시간은 평가 시각과 최적화 경로에도 의존한다.

공식 `make_global_eval` 경로는 normal 평가 모델을 사용한다. speculative 반영 수는 `spec_model`에 집계되고 결합된 업데이트를 센다. 이 모델은 이후 speculative 작업에 쓰인다. 따라서 지연 개선을 확인하더라도 평가 모델이나 TTA의 개선을 별도로 검증해야 한다. ρ 시계열은 초기값과 변화 시각을 저장한다. p95는 nearest-rank 방식이며, access 바이트와 공용 uplink 바이트는 링크별로 기록한다. `runner_wall_s`는 standalone 루프와 Predictor 종료 정리를 포함하고, `experiment_wall_s`는 데이터 로딩과 초기화부터 학습 프로세스가 종료될 때까지 잰다.

## 실험 재현

`scripts/run_traffic_experiment.py`는 공식 예제 YAML을 기반으로 `traffic.enabled=True`를 지정한다. 기본값인 `False`에서는 기존 standalone 전달 루프를 사용한다. FEMNIST의 train/validation/test 비율을 70/10/20으로 조정하고 기존 캐시와 섞이지 않도록 `data/traffic_femnist`를 사용한다. 데이터 전처리 seed는 1234로 고정한다. 실험 seed는 장치 표본, 클라이언트 선택, 학습 및 별도 Predictor 프로세스에 적용한다. 공식 Predictor의 비동기 요청과 동기화 동작을 유지하므로 운영체제와 PyTorch 환경에 따라 학습 반복 횟수나 수치에 차이가 날 수 있다. FedAvg는 같은 normal 선택 규칙과 장치 특성을 적용하고 speculative 학습을 시작하지 않는다. 각 결과의 `rounds[].normal_clients`로 실제 sampling을 검증할 수 있다.

### 50라운드 비교와 보조 실험

```bat
python scripts\run_traffic_experiment.py study --cpu --jobs 4 --resume
python scripts\plot_traffic_results.py --stage study
```

- 주 실험은 X, 공유 30 Mbps에서 시드 12345, 12346, 12347마다 5개 방식을 별도로 학습한다. 그래프 생성 전에 동일 시드의 느린 장치 목록, 모든 라운드의 normal 참여자와 SwiftFL이 실제 반영한 speculative 참여자가 일치하는지 검사한다.
- 보조 실험은 첫 시드에서 5개를 더 학습한다. X에서 ρ를 5%로 고정한 경우와 낮음/높음 기준을 각각 (1초, 3초), (3초, 10초), (5초, 15초)로 바꾼 세 경우를 비교한다. 원래 기준 (0.1초, 0.3초)과 고정 30% 결과는 주 실험에서 가져온다. 나머지 한 번은 D, 100 Mbps에서 원래 Adaptive를 실행한다. 단일 시드의 보조 결과를 전체 시드의 평균과 섞지 않는다.
- SwiftFL의 9~50라운드에는 실행당 normal 420개, speculative 126개가 있다. `spec_active`는 실제로 두 정원을 모두 요구한 라운드만 모은다. p95는 해당 라운드의 모든 normal chunk 대기시간을 모아 계산한다. 비교 그림의 막대는 시드별 지표의 산술평균이고 가는 선은 시드 간 최솟값과 최댓값이다.
- `min_rho_fraction_when_contested`는 두 큐가 모두 차 있어 다음 chunk를 선택할 때 ρ가 최솟값에 있었던 **선택 횟수의 비율**이다. 빈 큐가 있는 시간이나 실제 전송 바이트 비율과 구분한다. D에서는 용량 감소 30초 전부터 복구 120초 후까지 100 ms마다 선두 대기시간을 기록한다.
- 10라운드마다 검증한다. TTA는 검증 정확도가 70% 이상으로 처음 관측된 시각이다. 테스트 정확도가 70%를 넘더라도 검증 목표 도달로 처리하지 않는다.
- `--resume`은 실행 옵션과 완료 검증을 통과한 기존 결과를 재사용한다. 처음부터 학습하려면 이 옵션을 뺀다. 메모리가 부족하면 `--jobs 1`로 줄인다. 시드와 라운드를 변경하면 실행과 그림 생성 두 명령에 같은 `--seeds`, `--rounds`를 지정한다.
- 결과는 `exp/traffic/study/figures_r50_s12345_12346_12347/`에 모인다. `rounds.html`과 PNG 3개를 같은 폴더에 두면 그래프 링크가 작동한다. `results.json`에는 각 지표와 `exp/traffic/study/` 기준 원본 JSON의 상대 경로가 들어 있다.

### 단위 테스트와 기존 실행 단계

저장소 루트에서 실행한다.

```powershell
python -m unittest discover -s tests -v
python scripts/run_traffic_experiment.py smoke --cpu
python scripts/run_traffic_experiment.py pilot --cpu
python scripts/run_traffic_experiment.py compare --cpu
python scripts/run_traffic_experiment.py full --cpu
```

`smoke`는 합성 LEAF 입력에서 실제 ConvNet2와 공식 SwiftFL worker를 10라운드 실행한다. `pilot`은 실제 FEMNIST에서 adaptive 한 방식을, `compare`는 5개 방식 모두를 새로 학습한다. 두 명령의 기본 조건은 H, 30 Mbps, seed 12345, 10라운드, validation 목표 70%다. `full`은 500라운드 예산에서 seed 12345/12346/12347, H/X/D, 10/30/100 Mbps, 5개 방식을 실행한다. 결과는 `exp/traffic/<단계>/femnist/<실험명>/traffic_metrics.json`에 기록된다.

실행 스크립트에서 D의 기본 용량 감소 구간은 9라운드 첫 모델 다운로드를 요청한 시점으로부터 30~100초 후다. FedAvg도 같은 라운드 기준을 적용한다. `--drop-start 15 --drop-end 45`처럼 지정하면 학습 시작 시각을 기준으로 하는 절대 구간을 사용한다. 직접 YAML로 실행할 때는 원래의 절대 구간 15~45초가 기본이고 `traffic.drop_after_warmup=True`로 상대 구간을 선택할 수 있다.

## 기존 10라운드 파일럿 결과

네트워크 및 측정 단위 테스트 9개를 통과했다. 실제 standalone smoke는 10라운드를 완료하고 speculative 업데이트 6개를 반영했다. 실제 FEMNIST adaptive pilot도 speculative 업데이트 6개를 반영했다. 시뮬레이션 시간은 845.58초, CPU에서 데이터 로딩을 포함한 실행시간은 72.32초였다.

실제 FEMNIST 다섯 방식 비교에서 10라운드 모두의 normal 클라이언트 ID가 일치했다. 아래 결과는 H·30 Mbps·seed 12345이며, 전체 지표는 `exp/traffic/compare/summary_H_30mbps_s12345_r10.csv`와 각 실행의 JSON에 있다.

| 방식 | normal chunk 대기 평균 / p95 (초) | 최종 집계 (시뮬레이션 초) | 최종 test accuracy |
| --- | ---: | ---: | ---: |
| SwiftFL FIFO | 13.87 / 28.24 | 845.58 | 18.55% |
| SwiftFL strict priority | 13.87 / 28.24 | 845.58 | 18.55% |
| SwiftFL fixed share | 14.38 / 32.17 | 845.58 | 18.55% |
| SwiftFL adaptive share | 13.94 / 28.77 | 845.58 | 18.55% |
| FedAvg | 13.87 / 28.24 | 803.31 | 14.72% |

Adaptive의 normal 대기 p95는 fixed보다 낮았고 FIFO보다 높았다. 네 SwiftFL 방식 모두 0 기반 라운드 8과 9에서 마지막 speculative 결과를 받은 직후 집계했다. 다섯 방식 모두 validation 70% 목표에 미도달했다. 3개 seed의 전체 행렬은 위 실행 명령으로 재현할 수 있다.
