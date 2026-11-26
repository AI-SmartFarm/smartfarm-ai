# smartfarm-ai
GrowCare AI 모델 학습·추론 (Python)

## 병해충 진단 모델

- **모델**: RF-DETR-Small, 5개 작물(고추/딸기/상추/오이/토마토)의 14개 클래스(질병 9종 + 정상 5종) 탐지
- **현재 기본 설정**: [`models/model_config.json`](models/model_config.json)의 `rfdetr-v6p1_severity-v16`
- **체크포인트**: [`models/rfdetr-s-refined-v6/last_ema.pth`](models/rfdetr-s-refined-v6/last_ema.pth) — 기존 학습에서 선택한 EMA를 패키징한 파일
  - 추론 해상도는 체크포인트에 저장되지 않으므로 항상 **640**으로 명시
  - 기본 confidence threshold **0.15**, 작물 지정, 전체 프레임과 좌우 반전 추론. `_detection_policy.json`의 정상/병해 판단 규칙은 이 해상도·체크포인트·입력 설정에 묶여 있음
- **데이터셋 계보**: AIHub "071.시설 작물 질병 진단" → 촬영 그룹 분리·생육 단계 계층화 → 배경 스왑/모자이크 합성 증강으로 파인튜닝
- 수치는 AIHub 사진을 업로드하는 시연 조건에서 측정했으며, 아래의 평가 코호트·판정 비율과 함께 해석

## 중증도 판정 모델

- **모델**: 질병별 분류기 9개와 모델 결합. 현재 `models/severity-v16-presence1/` 사용 — 병변과 사진 전체를 분석
- **중증도 정확도**: 병명·위치를 맞힌 1,156장에서 원래 3단계 분류는 74.1%. 제한 모드에서는 중증도에 답한 335장에서 83.3%이며, 전체 1,391장 중 답변 비율은 27.4%
- 검증 근거 부족 단계와 낮은 신뢰도에서는 `level="판정 불가"`, `risk_code=null`, `confidence=null`, `low_confidence=true`를 반환. 질병 탐지·조치 안내는 계속 제공
- 모델 파일이 없는 질병은 중증도만 생략되고 진단은 그대로 진행

## 설치 및 실행

Git LFS를 설치한 뒤 아래 명령으로 실행에 필요한 가중치만 내려받습니다. 탐지 모델 1개와 중증도 모델 9개의 용량은 약 1.34 GiB입니다. Python 3.11에서 검증했습니다.

```sh
git lfs install
git -c filter.lfs.smudge="git-lfs smudge --skip" -c filter.lfs.process="git-lfs filter-process --skip" clone --single-branch --branch codex/latest-ai-diagnosis https://github.com/AI-SmartFarm/smartfarm-ai.git
cd smartfarm-ai
git lfs pull --include="models/rfdetr-s-refined-v6/*,models/severity-v16-presence1/*"
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/full_pipeline.py --image path/to/photo.jpg --crop tomato
```

설치에 사용한 Python으로 추론과 서버를 실행합니다. CUDA를 사용할 때는 환경에 맞는 PyTorch 2.11.0과 torchvision 0.26.0 빌드를 설치합니다. 가중치 파일을 열었을 때 `version https://git-lfs.github.com/spec/v1`로 시작하면 LFS 포인터만 받은 상태이므로 `git lfs pull`을 다시 실행합니다.

와이드 앵글(고정 카메라) 샷처럼 병변이 프레임에서 작게 나오는 경우 `--tiles 3` 옵션 사용.

## 디렉터리 구조

- `models/rfdetr-s-refined-v6/` — 현재 탐지 가중치와 클래스 매핑(`categories.json`)
- `models/severity-v16-presence1/` — 현재 중증도 가중치 9개와 박스·중증도 범위·정상/병해 판단 정책 JSON
- `models/model_config.json` — 기본 가중치 경로와 버전. 배포할 때 모델 파일과 위 정책 JSON을 함께 보존
- `scripts/` — 학습(`train_rfdetr.py`), 단독 추론(`infer_rfdetr.py`), 전체 파이프라인(`full_pipeline.py`)
- `data/disease_knowledge.json` — 질병별 원인/증상/예방·대응 지식베이스 (9개 클래스 전체 수록)

## AI 서버 실행과 외부 공개

```sh
python -m uvicorn api:app --app-dir scripts --host 127.0.0.1 --port 8000
```

- 서버를 시작하기 전에 `API_KEY` 또는 `AI_SERVICE_JWT_SECRET`을 환경변수로 설정합니다. 팀 백엔드에서 호출할 때는 백엔드와 같은 서비스 인증 설정을 사용합니다.
- `API_KEY`를 설정하면 `/diagnose`가 `X-API-Key` 헤더를 요구한다 (없거나 틀리면 401). `/health`는 인증 없이 열려 있다. `GET /ping`은 키를 검사하고 `{"status":"ok"}`를 돌려줘서, 호출하는 쪽이 키가 맞는지 확인하는 데 쓴다.
- 배포된 백엔드가 호출해야 하면 Tailscale Funnel로 연다: `tailscale funnel --bg 8000` — 출력되는 `https://<PC이름>.<tailnet>.ts.net` 주소가 백엔드의 `AI_SERVICE_URL`이 된다. 재부팅해도 주소가 바뀌지 않는다. 공개 주소이므로 `API_KEY`를 반드시 설정한다.
- 계정 없는 퀵 터널은 재시작할 때마다 주소가 바뀌고 가동을 보장하지 않는다. 터널을 열 때는 반드시 `API_KEY`를 설정한다.

### 백엔드 서비스 JWT
`AI_SERVICE_JWT_SECRET`을 백엔드와 동일하게 설정한다(UTF-8 32바이트 이상, 기기용 JWT_SECRET과 다른 키).
`/ping`, `/diagnose`는 HS256 Bearer JWT의 서명, iss=smartfarm-backend, aud=smartfarm-ai, iat, exp 및 최대 60초 수명을 검증한다.
전환 중에는 API_KEY도 허용한다. 잘못된 Bearer 토큰은 API 키로 우회하지 못한다.
백엔드 JWT 연결을 확인한 뒤 API_KEY를 제거하면 JWT 전용이다. 인증 설정이 없으면 보호 경로는 401을 반환한다. `/health`는 공개 상태 확인이다.
인증 단위 테스트: `python -m unittest discover -s tests -p test_service_auth.py -v`
# 2026-10-30 중증도 모델 갱신

`models/model_config.json`에서 시연용 기본 가중치를 읽습니다. 당시 채택 모델 묶음은 `rfdetr-v6_severity-v4`이며 기존 모델 파일은 보존했습니다. 입력 해상도가 다른 중증도 모델과 모델 결합도 체크포인트 메타데이터로 처리합니다.

실행 중인 AI 서버는 재시작해야 새 가중치를 읽습니다. `DETECTOR_PATH`, `SEVERITY_DIR`, `MODEL_VERSION` 등 명시적인 환경변수 설정은 이 기본값보다 우선합니다. API 응답의 `model_version`으로 실제 사용 모델을 확인하세요.

이 갱신은 모든 질병의 중증도 향상을 뜻하지 않습니다. 평가를 통과한 고추 바이러스병 후보만 추가 채택했고, 나머지는 기존 모델을 유지합니다. 비교 결과와 한계는 프로젝트 상위 `experiments/severity_20261030/FINAL_RESULTS.md`, 시연용 성공 예시는 `experiments/severity_20261030/demo_verified/`에 있습니다. 성공 예시로 선별한 사진을 정확도 계산에 사용하면 안 됩니다.

## 2026-11-06 중증도 정확도 개선

현재 기본 모델은 `models/model_config.json`의 **`rfdetr-v6_severity-v15`**입니다. 위의 v2/v4 수치는 이전 모델의 기록입니다. 병해 탐지기는 v6을 유지하고, 중증도는 병변 384px와 사진 전체 224px를 함께 학습한 ConvNeXt 모델을 질병별로 채택했습니다. 초기·중기·말기의 순서와 같은 촬영 그룹 내 단계 차이를 학습하며, 딸기 잿빛곰팡이병은 기존 분류기·새 분류기·탐지 특징 분류기를 결합합니다. 다른 질병은 검증된 기존 가중치를 유지합니다.

같은 1,391장의 질병 사진에서 **병명·대표 박스 IoU≥0.5·중증도를 모두 맞히는 성공률은 804/1,391(57.8%) → 857/1,391(61.6%)**입니다. 병명과 위치를 맞힌 1,156장에 한정한 중증도 정확도는 **69.6% → 74.1%**입니다. 기존 189장 시연 코호트는 캐시 이미지에서 102→112장, 압축 전 원본 업로드에서 102→108장을 맞혔습니다. 모든 사진과 참고용 판정을 포함했으며, 질병 사진만으로 계산한 수치이므로 정상/병해 구분 정확도를 뜻하지 않습니다.

토마토 잎곰팡이병의 중기→초기 오류는 49→35건으로 감소했습니다. 고추 마일드모틀바이러스의 같은 오류 51건은 아직 개선되지 않았습니다. 오이의 표본 부족 단계는 참고용 표시를 유지합니다. 반복 사용한 개발 검증 데이터에서 모델을 채택했으므로 독립적인 새 테스트의 정확도로 해석하면 안 됩니다. 결과·단계별 혼동행렬·채택/기각 사유는 [`../experiments/severity_accuracy_20261106/results.json`](../experiments/severity_accuracy_20261106/results.json)에 있습니다.

실행 중인 서버는 가중치를 자동으로 다시 읽지 않습니다. 다음 서버 시작 시 새 기본 모델을 사용하며, 명시적인 환경변수 지정은 계속 우선합니다. API의 `model_version`으로 실제 사용 버전을 확인하세요.

## 2026-11-06 중증도 판정 범위 제한

기본 설정을 `rfdetr-v6_severity-v16`으로 갱신했습니다. 분류기 가중치는 v15와 동일하며, `_severity_scope.json`으로 자료 부족·검증 미달 단계와 신뢰도가 낮은 결과를 보류합니다. 제외한 단계를 다른 단계로 바꾸거나 남은 단계의 확률을 재정규화하지 않습니다. 병명·위치·조치 안내는 그대로 반환합니다.

보류 응답은 `severity.level="판정 불가"`, `risk_code=null`, `confidence=null`, `low_confidence=true`입니다. `reason`은 학습 자료 부족, 검증 그룹 부족, 검증 정밀도 미달, 신뢰도 미달을 구분합니다. 백엔드도 null을 정상(0)으로 변환하지 않고 보존합니다.

오이 모자이크병은 학습 중기 27장·말기 3장, 보정 자료는 초기 10장뿐이어서 중증도 전체를 보류합니다. 고추 점무늬병도 별도 보정 촬영 그룹이 하나라 확정 단계를 제공하지 않습니다. 다른 질병도 단계별 기준과 신뢰도 기준을 모두 통과한 경우에만 답합니다. 같은 촬영 그룹은 실제 동일 개체임이 확인된 식물 식별자가 아닙니다.

1,391장 중 중증도를 답한 사진은 **381장(27.4%)**, 그중 병명·위치까지 모두 맞힌 것은 **279장(73.2%)**입니다. 병명과 위치가 맞고 중증도를 답한 335장에 한정하면 **279/335=83.3%**입니다. 보류를 성공으로 세지 않는 전체 성공률은 **279/1,391=20.1%**입니다. 기존 v15의 74.1%를 83.3%로 재학습 개선한 것이 아니라, 답변 범위를 좁힌 결과입니다.

원본 189장 업로드 재현에서는 63장(33.3%)에 중증도를 답했고, 병명·위치·중증도를 모두 맞힌 것은 그중 49장(77.8%)입니다. 나머지 126장에는 중증도 판정 불가를 표시합니다. 추정 정확도와 판정 비율을 함께 전달하세요. 새 독립 데이터에서 확인된 제품 정확도를 뜻하지 않습니다. 상세 근거와 질병별 지원 단계는 [`../experiments/severity_scope_20261106/results.json`](../experiments/severity_scope_20261106/results.json)에 있습니다.

## 2026-11-06 추가 개선 결과

최종 기본 설정은 **`rfdetr-v6p1_severity-v16`**입니다. 정상 신호가 강하고 병해 후보가 약한 경우를 보정 자료에서 정한 기준으로 걸러냅니다. 규칙은 정상 최대 점수≥0.6이면서 병해 최대 점수<정상 최대 점수×0.75일 때 병해 후보를 제외하는 것입니다. 기본 해상도 640·threshold 0.15·tiles 1에서만 적용하며, 다른 해상도나 가중치에는 보정 규칙을 재사용하지 않습니다.

동일한 2,908장(정상 1,200장·질병 1,708장)의 병해 발생 유무 비교에서 정상 오탐은 **84→42건(7.0%→3.5%)**, 발생 유무 정확도는 **97.04%→98.45%**입니다. 질병 사진의 탐지 성공은 **1,706→1,705장**으로 한 장 줄었습니다. 질병명·박스·중증도까지 모두 맞힌 비율을 98.45%라고 해석하면 안 됩니다. 오이 정상 오탐은 23/240(9.6%)으로 다른 작물보다 높습니다.

704 해상도 탐지 추가 학습 3회, 실제 탐지 영역을 사용하는 중증도 추가 학습 5회, 주변 영역 확장 추론 및 비선형 박스 선택을 비교했습니다. 중증도 추가 학습 후보는 일부 단계나 시연 사진에서 악화되어 채택하지 않았습니다. 탐지 추가 학습도 위치 누락률이 7.03%→7.61%로 늘어 기존 가중치를 유지했습니다. 중증도 가중치·지원 범위와 위 189장 응답은 기존과 같습니다. 바뀐 것은 검증을 통과한 정상/병해 판단 규칙입니다.

35개 단위 테스트, 같은 정상 사진이 기존 API에서는 병해로 오탐되고 개선 API에서는 정상으로 반환되는 재현, 원본·캐시 각 189장의 동일성 검증을 완료했습니다. 원본 자료는 수정하지 않았고, 반복 사용한 개발 검증 데이터의 결과입니다. 상세 근거는 [`../experiments/refinement_20261106/results.json`](../experiments/refinement_20261106/results.json)에 있습니다. 실행 중인 서버는 재시작 시 새 기본 설정을 읽으며 명시적인 환경변수 설정이 우선합니다.
