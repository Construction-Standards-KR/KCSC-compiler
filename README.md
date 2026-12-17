# KCSC 오프라인 컴파일러

[KCSC-pipeline](https://github.com/Construction-Standards-KR/KCSC-pipeline)이 수집한 API 스냅샷을 [KCSC 아카이브](https://github.com/Construction-Standards-KR/KCSC)의 판본별 Markdown, 원본 이미지, 색인어와 참조관계로 변환합니다. 오프라인 본문 변환은 KCSC API 키나 브라우저를 사용하지 않습니다.

## 입력과 출력

| 단계 | 파일·자료 |
| --- | --- |
| 입력 | 배치 목록 `batch.json`과 원천 ID를 확인할 수 있는 책자별 CodeViewer JSON |
| 발행 결과 | `revisions/`의 판본별 Markdown·`keywords.json`·`catalogue.json`·`references.json`, 책자 `index.json`, 이미지 원본 |
| 로컬 검토용 | `last_run.json`, 판본별 `audit.json`·`api_repairs.json`, 룰유닛 및 선택 생성 대상 Parquet |

색인어는 `bareun-baropy` 내장 서버로 절 제목과 본문에서 추출합니다. 초기 모델 다운로드와 인증에 `BAREUN_API_KEY`가 필요하지만, 책자 본문을 형태소 분석 클라우드로 보내지 않습니다.

## 변환과 검증 기준

- API 응답의 책자 코드와 원천 ID를 대조한 뒤 표시된 순서와 절 번호를 보존합니다. 번호와 앞뒤 절·본문이 근거를 제공하는 경우에만 제목 또는 본문을 보정합니다.
- 표의 행·셀과 이미지 개수를 확인하고 원본 이미지 바이트를 보관합니다. 원문 일부가 손실되어 근거 없이 복원해야 하는 경우에는 사유를 남기고 발행을 보류합니다.
- 절·식·표·그림 참조는 해당 번호와 판본이 확인될 때 연결합니다. 책자만 언급된 경우는 제외하고 미확인 대상은 별도로 기록합니다.

## 수식 이미지 문자 변환

원천의 `data-script`가 있으면 이미지 SHA-256에 연결해 보관합니다. Gemini OCR은 일반 문장, 표, 용어·기호 정의와 그림 캡션 안의 이미지 및 번호 없는 독립 수식까지 확인합니다. 그림 캡션과 짝을 이루는 독립 그림과 이미 변환 기록이 있는 이미지는 건너뜁니다. 식 번호나 판본이 달라도 같은 이미지의 기록은 재사용합니다. 판본 Markdown과 `latest.md`에는 저장된 LaTeX와 일반 텍스트를 표시합니다. 변환 결과가 없으면 원본 이미지를 표시합니다. 번호가 붙은 식은 번호를 유지합니다. 원본 이미지가 들어 있는 본문은 `revisions/<판본>.source.md`에 보관합니다. HTML 표 안의 LaTeX는 복사할 수 있는 코드로 표시합니다.

결과는 아카이브 `data/formulas/<이미지 SHA-256>.json`에 저장합니다. `latex`와 `text`는 검수 전 OCR 결과입니다. 모델이 그림으로 분류했거나 판독을 확신하지 못하면 `image` 또는 `uncertain`으로 기록하며 같은 이미지를 반복 호출하지 않습니다. 사람이 수정한 기록에는 `reviewed: true`를 표시할 수 있습니다.

이미 보관한 한 책자에서 최대 12개를 변환하는 예시입니다. 환경 변수 `GEMINI_API_KEY`를 사용하거나 `--env-file`에 로컬 설정 파일을 지정합니다.

```sh
python -B formula_ocr.py --archive ../KCSC/data --book KDS314020 --limit 12 --env-file ../../.env
```

저장된 변환 결과만 본문에 반영하려면 위 명령의 `--limit 12 --env-file ../../.env` 대신 `--render-only`를 사용합니다.

## 로컬 변환

[파이프라인 예제](https://github.com/Construction-Standards-KR/KCSC-pipeline#로컬에서-한-책자-수집)로 spool을 만든 후 이 저장소 루트에서 실행합니다. 원본 spool과 작업 폴더는 발행 경로 밖에 둡니다.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
python compile_api.py --spool ../kcsc-local/spool/batch-01 --output ../kcsc-local/data --work ../kcsc-local/compiler-work
```

`--refresh-keywords`는 색인어 갱신 모드로 수집된 배치에만 사용합니다. 같은 API 본문과 절 구성을 확인한 판본의 색인어만 교체하며, Markdown·이미지·참조관계·절 코드는 바꾸지 않습니다. 건너뛴 사유는 `data/_inventory/keyword_refresh.json`에서 확인할 수 있습니다.
